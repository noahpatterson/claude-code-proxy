//! Anthropic Messages → OpenAI chat.completions request translation.

use serde::Serialize;
use serde_json::{Value, json};

use crate::anthropic::schema::MessagesRequest;
use crate::providers::translate_shared::{
    ContentBlock, flatten_system_text, image_source_to_url, normalize_content,
};

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionsRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

pub fn translate_request(
    req: &MessagesRequest,
    upstream_model: &str,
) -> Result<ChatCompletionsRequest, anyhow::Error> {
    // API for Cursor (especially some models like grok-4.5) rejects
    // `role: system`. Fold all system text into the first user turn.
    let mut system_chunks: Vec<String> = Vec::new();
    if let Some(system) = flatten_system_text(req.extra.get("system")) {
        system_chunks.push(system);
    }

    let mut messages = Vec::new();
    for msg in &req.messages {
        match msg.role.as_str() {
            "system" => {
                if let Some(text) = message_text_content(msg) {
                    system_chunks.push(text);
                }
            }
            "user" => messages.extend(translate_user_message(msg)?),
            "assistant" => messages.push(translate_assistant_message(msg)?),
            other => anyhow::bail!("unsupported role: {other}"),
        }
    }

    if !system_chunks.is_empty() {
        let system_block = system_chunks.join("\n\n");
        prepend_system_to_first_user(&mut messages, &system_block);
    }

    let tools = read_tools(req);
    let tool_choice = read_tool_choice(req);

    Ok(ChatCompletionsRequest {
        model: upstream_model.to_string(),
        messages,
        // Always stream upstream; non-stream Claude requests accumulate locally
        // (same approach as Kimi — OpenAI SSE is easier to normalize).
        stream: true,
        stream_options: Some(StreamOptions {
            include_usage: true,
        }),
        max_tokens: req.max_tokens.filter(|v| *v > 0),
        tools,
        tool_choice,
    })
}

fn message_text_content(msg: &crate::anthropic::schema::Message) -> Option<String> {
    match &msg.content {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Array(items) => {
            let text = items
                .iter()
                .filter_map(|item| item.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() {
                None
            } else {
                Some(text)
            }
        }
        _ => None,
    }
}

fn prepend_system_to_first_user(messages: &mut Vec<Value>, system: &str) {
    let wrapped = format!("<system>\n{system}\n</system>");
    if let Some(first_user) = messages.iter_mut().find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
    {
        match first_user.get_mut("content") {
            Some(Value::String(content)) => {
                *content = format!("{wrapped}\n\n{content}");
            }
            Some(Value::Array(parts)) => {
                parts.insert(0, json!({"type": "text", "text": wrapped}));
            }
            _ => {
                first_user
                    .as_object_mut()
                    .expect("user message object")
                    .insert("content".into(), Value::String(wrapped));
            }
        }
    } else {
        messages.insert(0, json!({"role": "user", "content": wrapped}));
    }
}

fn translate_user_message(
    msg: &crate::anthropic::schema::Message,
) -> Result<Vec<Value>, anyhow::Error> {
    let blocks = normalize_content(&msg.content, json!({}));
    let mut out = Vec::new();
    let mut content_parts: Vec<Value> = Vec::new();

    for block in blocks {
        match block {
            ContentBlock::Text { text } => {
                content_parts.push(json!({"type": "text", "text": text}));
            }
            ContentBlock::Image { source } => {
                let url = image_source_to_url(&source);
                content_parts.push(json!({
                    "type": "image_url",
                    "image_url": {"url": url}
                }));
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => {
                if !content_parts.is_empty() {
                    out.push(json!({
                        "role": "user",
                        "content": flatten_parts(&content_parts),
                    }));
                    content_parts.clear();
                }
                out.push(json!({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": tool_result_text(&content),
                }));
            }
            ContentBlock::ToolUse { .. } | ContentBlock::Thinking { .. } => {}
        }
    }

    if !content_parts.is_empty() {
        out.push(json!({
            "role": "user",
            "content": flatten_parts(&content_parts),
        }));
    }

    if out.is_empty() {
        out.push(json!({"role": "user", "content": ""}));
    }
    Ok(out)
}

fn translate_assistant_message(
    msg: &crate::anthropic::schema::Message,
) -> Result<Value, anyhow::Error> {
    let blocks = normalize_content(&msg.content, json!({}));
    let mut text = String::new();
    let mut tool_calls = Vec::new();

    for block in blocks {
        match block {
            ContentBlock::Text { text: t } => {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&t);
            }
            ContentBlock::ToolUse { id, name, input } => {
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": serde_json::to_string(&input).unwrap_or_else(|_| "{}".into()),
                    }
                }));
            }
            _ => {}
        }
    }

    let mut message = json!({
        "role": "assistant",
        "content": if text.is_empty() { Value::Null } else { Value::String(text) },
    });
    if !tool_calls.is_empty() {
        message
            .as_object_mut()
            .expect("object")
            .insert("tool_calls".into(), Value::Array(tool_calls));
    }
    Ok(message)
}

fn flatten_parts(parts: &[Value]) -> Value {
    if parts.len() == 1
        && parts[0].get("type").and_then(|v| v.as_str()) == Some("text")
    {
        return parts[0]
            .get("text")
            .cloned()
            .unwrap_or(Value::String(String::new()));
    }
    Value::Array(parts.to_vec())
}

fn tool_result_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| item.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    }
}

fn read_tools(req: &MessagesRequest) -> Option<Vec<Value>> {
    let tools = req.extra.get("tools")?.as_array()?;
    let mapped: Vec<Value> = tools
        .iter()
        .filter_map(|tool| {
            let name = tool.get("name")?.as_str()?;
            let description = tool.get("description").and_then(|v| v.as_str());
            let parameters = tool
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            }))
        })
        .collect();
    if mapped.is_empty() {
        None
    } else {
        Some(mapped)
    }
}

fn read_tool_choice(req: &MessagesRequest) -> Option<Value> {
    match req.extra.get("tool_choice") {
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Some(json!("auto")),
            "none" => Some(json!("none")),
            "any" | "required" => Some(json!("required")),
            _ => None,
        },
        Some(Value::Object(map)) => match map.get("type").and_then(|v| v.as_str()) {
            Some("auto") => Some(json!("auto")),
            Some("none") => Some(json!("none")),
            Some("any") => Some(json!("required")),
            Some("tool") => {
                let name = map.get("name")?.as_str()?;
                Some(json!({
                    "type": "function",
                    "function": {"name": name}
                }))
            }
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::schema::MessagesRequest;

    #[test]
    fn folds_system_into_first_user_and_accepts_system_message_role() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "cursorapi:grok-4.5",
            "max_tokens": 16,
            "system": "be brief",
            "messages": [
                {"role": "system", "content": "also this"},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap();

        let translated = translate_request(&req, "grok-4.5").unwrap();
        assert!(
            translated
                .messages
                .iter()
                .all(|m| m.get("role").and_then(|v| v.as_str()) != Some("system")),
            "must not emit role=system: {:?}",
            translated.messages
        );
        let user = &translated.messages[0];
        assert_eq!(user["role"], "user");
        let content = user["content"].as_str().unwrap();
        assert!(content.contains("<system>"));
        assert!(content.contains("be brief"));
        assert!(content.contains("also this"));
        assert!(content.contains("hi"));
    }
}
