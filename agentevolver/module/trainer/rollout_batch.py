"""Align environment rollouts with their original dataset rows."""

from verl import DataProto


def union_gen_batch_via_task_id(
    tasks, batch: DataProto, gen_batch_output: DataProto
) -> DataProto:
    """Attach the source prompt's UID and metadata to each generated sample.

    Args:
        tasks: Tasks in the order passed to ParallelEnvManager.rollout.
        batch: One row per input task.
        gen_batch_output: Generated samples, possibly filtered or reordered.

    Returns:
        The merged batch in generated sample order.

    Raises:
        ValueError: If a rollout cannot be mapped unambiguously to a source row.
    """
    task_ids = gen_batch_output.non_tensor_batch["task_ids"]
    if gen_batch_output.batch is not None and "group_ids" in gen_batch_output.batch:
        # ParallelEnvManager records the source row (data_id) for every sample.
        # Different queries in the same environment can share a task_id.
        indices = gen_batch_output.batch["group_ids"].tolist()
        for index, task_id in zip(indices, task_ids):
            if not 0 <= index < len(tasks) or tasks[index].task_id != task_id:
                raise ValueError(
                    f"Invalid rollout group_id {index} for task_id {task_id!r}"
                )
    else:
        # Older rollout producers only supplied task_ids.
        by_id = {task.task_id: i for i, task in enumerate(tasks)}
        if len(by_id) != len(tasks):
            raise ValueError("Rollouts with duplicate task IDs require group_ids")
        indices = [by_id[task_id] for task_id in task_ids]

    return batch.select_idxs(indices).union(gen_batch_output)
