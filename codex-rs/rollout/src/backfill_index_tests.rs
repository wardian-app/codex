#![allow(warnings, clippy::all)]

use super::test_hook;
use super::test_hook::Stage;
use super::*;
use crate::metadata::backfill_sessions;
use codex_protocol::ThreadId;
use codex_state::BackfillStatus;
use codex_utils_absolute_path::test_support::PathExt;
use pretty_assertions::assert_eq;
use serde_json::json;
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

struct Fixture {
    home: TempDir,
    runtime: Arc<StateRuntime>,
}

impl Fixture {
    async fn new() -> Self {
        let home = tempfile::tempdir().expect("tempdir");
        let runtime = StateRuntime::init(
            codex_state::SqliteConfig::new_for_testing(home.path().abs()),
            "test-provider".to_string(),
        )
        .await
        .expect("initialize runtime");
        Self { home, runtime }
    }

    fn indexer(&self) -> RolloutIndexer<'_> {
        RolloutIndexer::new(self.runtime.as_ref(), self.home.path(), "test-provider")
    }

    /// `minute` orders rollouts and separates their modification times, as real sessions are.
    fn rollout(&self, minute: u32, name_suffix: &str, id: ThreadId) -> BackfillRolloutPath {
        let folder = self.home.path().join("sessions");
        std::fs::create_dir_all(&folder).expect("create sessions");
        let path = folder.join(format!(
            "rollout-2026-01-27T12-{minute}-56-{id}{name_suffix}.jsonl"
        ));
        let time = format!("2026-01-27T12:{minute}:56Z");
        let meta = json!({"timestamp": time, "type": "session_meta", "payload": {
            "id": id, "session_id": id, "timestamp": time, "cwd": self.home.path(),
            "originator": "cli", "cli_version": "0.0.0", "source": "cli",
            "model_provider": "test-provider"}});
        std::fs::write(&path, format!("{meta}\n{}", tokens(1))).expect("write rollout");
        let modified = UNIX_EPOCH + Duration::from_secs(1_769_517_000 + 60 * u64::from(minute));
        std::fs::File::options()
            .write(true)
            .open(&path)
            .expect("open rollout")
            .set_modified(modified)
            .expect("set modification time");
        BackfillRolloutPath {
            watermark: format!("sessions/{}", path.file_name().unwrap().to_string_lossy()),
            path,
            archived: false,
        }
    }

    async fn row(&self, id: ThreadId) -> Option<ThreadMetadata> {
        self.runtime.get_thread(id).await.expect("read thread")
    }
}

fn tokens(total: i64) -> String {
    let usage = json!({"input_tokens": total, "cached_input_tokens": 0, "output_tokens": 0,
        "reasoning_output_tokens": 0, "total_tokens": total});
    let event = json!({"timestamp": "2026-01-27T12:00:00Z", "type": "event_msg", "payload": {
        "type": "token_count", "rate_limits": null, "info": {
            "total_token_usage": usage, "last_token_usage": usage, "model_context_window": null}}});
    format!("{event}\n")
}

fn append(path: &Path, text: &str) {
    let mut file = std::fs::File::options()
        .append(true)
        .open(path)
        .expect("open rollout");
    file.write_all(text.as_bytes()).expect("append");
}

/// Append once, the first time `path` reaches `stage`. The writer never updates SQLite, so only
/// the indexer can bring the row up to date.
fn append_at(stage: Stage, path: PathBuf) {
    let mut done = false;
    test_hook::set(move |reached, at| {
        if !done && reached == stage && at == path {
            done = true;
            append(&path, &tokens(777));
        }
    });
}

#[tokio::test]
async fn appends_are_indexed_whenever_they_land() {
    for stage in [Stage::Read, Stage::Locked, Stage::Committed] {
        // The whole backfill, then the one-by-one path, then a rollout only settling can find.
        for route in ["batch", "separate", "settle"] {
            let fixture = Fixture::new().await;
            let id = ThreadId::new();
            let rollouts = [
                fixture.rollout(30, "", ThreadId::new()),
                fixture.rollout(31, "", id),
                fixture.rollout(32, "", ThreadId::new()),
            ];
            append_at(stage, rollouts[1].path.clone());
            match route {
                "batch" => {
                    backfill_sessions(&fixture.runtime, fixture.home.path(), "test-provider").await
                }
                "separate" => {
                    let mut indexer = fixture.indexer();
                    indexer.write_separately(&rollouts).await;
                    if stage == Stage::Read {
                        // Fresh without help from settling.
                        assert_eq!(fixture.row(id).await.expect("row").tokens_used, 777);
                    }
                    indexer.settle().await;
                }
                _ => fixture.indexer().settle().await,
            }
            let row = fixture.row(id).await.expect("row");
            assert_eq!(row.tokens_used, 777, "{route} {stage:?}");
        }
    }
}

#[tokio::test]
async fn a_rollout_that_never_stops_changing_is_created_but_not_replaced() {
    let fixture = Fixture::new().await;
    let (new, live) = (ThreadId::new(), ThreadId::new());
    let rollouts = [fixture.rollout(30, "", new), fixture.rollout(31, "", live)];
    let mut indexer = fixture.indexer();
    indexer.write(&rollouts[1..], None).await.expect("index");
    let mut row = fixture.row(live).await.expect("row");
    row.tokens_used = 5000;
    fixture
        .runtime
        .upsert_thread(&row)
        .await
        .expect("live update");

    test_hook::set(|stage, path| {
        if stage == Stage::Read {
            append(path, &tokens(2));
        }
    });
    assert!(indexer.index_batch(&rollouts).await);

    assert!(fixture.row(new).await.is_some());
    assert_eq!(fixture.row(live).await.expect("row").tokens_used, 5000);
    let state = fixture.runtime.get_backfill_state().await.expect("state");
    assert_eq!(state.last_watermark.as_ref(), Some(&rollouts[1].watermark));
}

#[tokio::test]
async fn a_reverted_thread_keeps_its_selected_rollout_while_it_exists() {
    let fixture = Fixture::new().await;
    let id = ThreadId::new();
    let old = fixture.rollout(30, "", id);
    let replacement = fixture.rollout(40, &format!("_{}", ThreadId::new()), id);
    let mut indexer = fixture.indexer();
    indexer
        .write(std::slice::from_ref(&replacement), None)
        .await
        .expect("index");
    // The backfill listed the old rollout before the revert, and reaches it afterwards.
    assert!(indexer.index_batch(std::slice::from_ref(&old)).await);
    indexer.settle().await;
    assert_eq!(
        fixture.row(id).await.expect("row").rollout_path,
        replacement.path
    );

    std::fs::remove_file(&replacement.path).expect("remove replacement");
    fixture.indexer().settle().await;
    assert_eq!(fixture.row(id).await.expect("row").rollout_path, old.path);
}

#[tokio::test]
async fn sqlite_only_edits_survive() {
    let fixture = Fixture::new().await;
    let id = ThreadId::new();
    let rollout = fixture.rollout(30, "", id);
    let text = std::fs::read_to_string(&rollout.path).expect("read rollout");
    let paginated = text.replacen(
        "\"payload\":{",
        "\"payload\":{\"history_mode\":\"paginated\",",
        1,
    );
    std::fs::write(&rollout.path, paginated).expect("write rollout");
    let mut indexer = fixture.indexer();
    indexer
        .write(std::slice::from_ref(&rollout), None)
        .await
        .expect("index");
    let edited = chrono::Utc::now() + chrono::Duration::hours(1);
    fixture
        .runtime
        .set_thread_memory_mode(id, "disabled")
        .await
        .expect("memory");
    fixture
        .runtime
        .update_thread_title(id, "Renamed")
        .await
        .expect("title");
    fixture
        .runtime
        .touch_thread_updated_at(id, edited)
        .await
        .expect("touch");
    let before = fixture.row(id).await.expect("row");

    indexer
        .write(std::slice::from_ref(&rollout), None)
        .await
        .expect("index again");

    let after = fixture.row(id).await.expect("row");
    assert_eq!(after.title, "Renamed");
    assert!(after.updated_at >= before.updated_at);
    let mode = fixture
        .runtime
        .get_thread_memory_mode(id)
        .await
        .expect("mode");
    assert_eq!(mode.as_deref(), Some("disabled"));
}

/// Resuming from the checkpoint does not start over: rows it covers are left alone. It does repair
/// a thread that has no row, and it invents nothing for deleted or unreadable rollouts.
#[tokio::test]
async fn resume_keeps_covered_rows_and_repairs_missing_ones() {
    let fixture = Fixture::new().await;
    let ids: Vec<ThreadId> = (0..6).map(|_| ThreadId::new()).collect();
    let rollouts: Vec<_> = ids
        .iter()
        .zip(30..)
        .map(|(id, minute)| fixture.rollout(minute, "", *id))
        .collect();
    let [covered, orphan, deleted, unreadable, checkpointed, pending] = ids[..] else {
        unreachable!()
    };
    std::fs::remove_file(&rollouts[2].path).expect("delete rollout");
    std::fs::write(&rollouts[3].path, "{malformed\n").expect("corrupt rollout");
    let mut first_run = fixture.indexer();
    first_run.write(&rollouts[..1], None).await.expect("index");
    first_run.write(&rollouts[4..5], None).await.expect("index");
    for id in [covered, checkpointed] {
        // A value the rollout does not have, so any reprocessing is visible.
        let mut row = fixture.row(id).await.expect("row");
        row.tokens_used = 777;
        fixture
            .runtime
            .upsert_thread(&row)
            .await
            .expect("live value");
    }
    let before = (fixture.row(covered).await, fixture.row(checkpointed).await);
    fixture
        .runtime
        .checkpoint_backfill(&rollouts[4].watermark)
        .await
        .expect("checkpoint");
    tokio::time::sleep(Duration::from_secs(2)).await; // The one second test lease expires.

    backfill_sessions(&fixture.runtime, fixture.home.path(), "test-provider").await;

    let after = (fixture.row(covered).await, fixture.row(checkpointed).await);
    assert_eq!(after, before);
    assert!(fixture.row(orphan).await.is_some());
    assert!(fixture.row(pending).await.is_some());
    assert_eq!(fixture.row(deleted).await, None);
    assert_eq!(fixture.row(unreadable).await, None);
    let state = fixture.runtime.get_backfill_state().await.expect("state");
    assert_eq!(state.status, BackfillStatus::Complete);
    assert_eq!(state.last_watermark.as_ref(), Some(&rollouts[5].watermark));
}
