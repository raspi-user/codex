use codex_app_server_protocol::DynamicToolCallOutputContentItem;
use codex_app_server_protocol::DynamicToolCallResponse;
use codex_core::CodexThread;
use codex_protocol::dynamic_tools::DynamicToolCallOutputContentItem as CoreDynamicToolCallOutputContentItem;
use codex_protocol::dynamic_tools::DynamicToolResponse as CoreDynamicToolResponse;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::DynamicToolCallResponseEvent;
use codex_protocol::protocol::Op;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;
use std::sync::Arc;
use tokio::sync::oneshot;
use tracing::error;

use crate::outgoing_message::ClientRequestResult;
use crate::server_request_error::is_turn_transition_server_request_error;

pub(crate) async fn on_call_response(
    call_id: String,
    receiver: oneshot::Receiver<ClientRequestResult>,
    conversation: Arc<CodexThread>,
) {
    let response = receiver.await;
    let (response, _error) = match response {
        Ok(Ok(value)) => decode_response(value),
        Ok(Err(err)) if is_turn_transition_server_request_error(&err) => return,
        Ok(Err(err)) => {
            error!("request failed with client error: {err:?}");
            fallback_response("dynamic tool request failed")
        }
        Err(err) => {
            error!("request failed: {err:?}");
            fallback_response("dynamic tool request failed")
        }
    };

    let DynamicToolCallResponse {
        content_items,
        success,
    } = response.clone();
    let core_response = CoreDynamicToolResponse {
        content_items: content_items
            .into_iter()
            .map(CoreDynamicToolCallOutputContentItem::from)
            .collect(),
        success,
    };
    if let Err(err) = conversation
        .submit(Op::DynamicToolResponse {
            id: call_id.clone(),
            response: core_response,
        })
        .await
    {
        error!("failed to submit DynamicToolResponse: {err}");
    }
}

pub(crate) async fn on_replayed_call_response(
    call_id: String,
    turn_id: String,
    namespace: Option<String>,
    tool: String,
    arguments: serde_json::Value,
    started_at: Instant,
    receiver: oneshot::Receiver<ClientRequestResult>,
    conversation: Arc<CodexThread>,
) {
    let response = receiver.await;
    let (response, error_text) = match response {
        Ok(Ok(value)) => decode_response(value),
        Ok(Err(err)) if is_turn_transition_server_request_error(&err) => return,
        Ok(Err(err)) => {
            error!("replayed request failed with client error: {err:?}");
            fallback_response("dynamic tool request failed")
        }
        Err(err) => {
            error!("replayed request failed: {err:?}");
            fallback_response("dynamic tool request failed")
        }
    };

    let DynamicToolCallResponse {
        content_items,
        success,
    } = response;
    let core_content_items = content_items
        .into_iter()
        .map(CoreDynamicToolCallOutputContentItem::from)
        .collect::<Vec<_>>();
    let output = response_payload(&core_content_items);
    let items = vec![ResponseItem::FunctionCallOutput {
        call_id: call_id.clone(),
        output,
    }];
    match conversation.inject_if_running(items.clone()).await {
        Ok(()) => {}
        Err(items) => {
            if let Err(err) = conversation.try_start_turn_if_idle(items).await {
                error!(
                    "failed to enqueue replayed dynamic tool output for call_id {call_id}: {err:?}"
                );
                return;
            }
        }
    }

    let event = DynamicToolCallResponseEvent {
        call_id,
        turn_id,
        completed_at_ms: now_unix_timestamp_ms(),
        namespace,
        tool,
        arguments,
        content_items: core_content_items,
        success,
        error: error_text,
        duration: started_at.elapsed(),
    };
    if let Err(err) = conversation.emit_dynamic_tool_response_event(event).await {
        error!("failed to emit replayed DynamicToolCallResponse event: {err}");
    }
}

fn decode_response(value: serde_json::Value) -> (DynamicToolCallResponse, Option<String>) {
    match serde_json::from_value::<DynamicToolCallResponse>(value) {
        Ok(response) => (response, None),
        Err(err) => {
            error!("failed to deserialize DynamicToolCallResponse: {err}");
            fallback_response("dynamic tool response was invalid")
        }
    }
}

fn fallback_response(message: &str) -> (DynamicToolCallResponse, Option<String>) {
    (
        DynamicToolCallResponse {
            content_items: vec![DynamicToolCallOutputContentItem::InputText {
                text: message.to_string(),
            }],
            success: false,
        },
        Some(message.to_string()),
    )
}

fn response_payload(
    content_items: &[CoreDynamicToolCallOutputContentItem],
) -> FunctionCallOutputPayload {
    let content_items = content_items
        .iter()
        .cloned()
        .map(FunctionCallOutputContentItem::from)
        .collect::<Vec<_>>();

    match content_items.as_slice() {
        [FunctionCallOutputContentItem::InputText { text }] => {
            FunctionCallOutputPayload::from_text(text.clone())
        }
        _ => FunctionCallOutputPayload::from_content_items(content_items),
    }
}

fn now_unix_timestamp_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or_default()
}
