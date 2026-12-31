from types import SimpleNamespace

import numpy as np
import pytest
import torch
from verl import DataProto

from agentevolver.module.trainer.rollout_batch import union_gen_batch_via_task_id


def merge(task_ids, rollout_ids, groups=None):
    tasks = [SimpleNamespace(task_id=tid) for tid in task_ids]
    batch = DataProto.from_dict(
        tensors={"row": torch.arange(len(tasks))},
        non_tensors={
            "uid": np.array(["u0", "u1", "u2"], dtype=object),
            "original_extras": np.array(
                [{"new_query": q} for q in ("a", "b", "c")], dtype=object
            ),
        },
    )
    tensors = {"responses": torch.arange(len(rollout_ids))}
    if groups is not None:
        tensors["group_ids"] = torch.tensor(groups)
    output = DataProto.from_dict(
        tensors=tensors,
        non_tensors={"task_ids": np.array(rollout_ids)},
    )
    return union_gen_batch_via_task_id(tasks, batch, output)


def test_shared_task_id_keeps_distinct_uids_after_filtering_and_reordering():
    merged = merge(["env", "dropped", "env"], ["env"] * 4, [2, 0, 0, 2])

    assert merged.non_tensor_batch["uid"].tolist() == ["u2", "u0", "u0", "u2"]
    assert [x["new_query"] for x in merged.non_tensor_batch["original_extras"]] == [
        "c",
        "a",
        "a",
        "c",
    ]
    assert merged.batch["row"].tolist() == [2, 0, 0, 2]
    assert merged.batch["responses"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("groups", [None, [2, 0, 0]])
def test_unique_task_ids_repeat_the_prompt_uid(groups):
    merged = merge(["a", "b", "c"], ["c", "a", "a"], groups)
    assert merged.non_tensor_batch["uid"].tolist() == ["u2", "u0", "u0"]


def test_duplicate_task_ids_without_source_rows_are_ambiguous():
    with pytest.raises(ValueError, match="require group_ids"):
        merge(["a", "b", "a"], ["a"])


@pytest.mark.parametrize("group", [-1, 1, 3])
def test_reject_invalid_or_mismatched_source_rows(group):
    with pytest.raises(ValueError, match="Invalid rollout group_id"):
        merge(["a", "b", "a"], ["a"], [group])
