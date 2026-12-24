from types import SimpleNamespace
from unittest.mock import Mock, patch

from agentevolver.module.context_manager import cmt_context_clip as clip


def test_remove_targets_header_instead_of_earlier_mention():
    manager = clip.SelfContextClipCMT.__new__(clip.SelfContextClipCMT)
    manager.latest_env_response_id = "ER002"
    manager.config = Mock()
    manager.config.actor_rollout_ref.rollout.context_template_clip_trigger_token_num = 1
    manager._get_seq_length = Mock(return_value=10)
    manager.clipped_before = False
    manager.tokenizer = Mock()
    manager.impl_new_request_from_previous_interaction = Mock(
        return_value=(None, '```json\n[{"id":"ER002","useful":false,"action":"remove"}]\n```')
    )
    manager.full_context = [
        SimpleNamespace(uuid=1, author="env", role="user", content="See ER002"),
        SimpleNamespace(uuid=2, author="env", role="user", content="stale"),
    ]
    interaction = [
        SimpleNamespace(
            build_from_uuid=msg.uuid,
            content_for_future=manager.post_tag_env_message_context(msg.content, msg.uuid, False),
        )
        for msg in manager.full_context
    ]
    with patch.object(clip, "ExtendedMessage", SimpleNamespace):
        manager.after_save_llm_output(interaction)
    assert [msg.author for msg in manager.full_context] == ["env", "env(discard)"]
