import pytest

from watch import recovery_scope


@pytest.mark.parametrize(
    "linked_counts, owners, archive, expected_linked, expected_verified",
    [
        ([0, 0], [], None, 0, 0),
        ([24, 23], ["a", "b"], None, 0, 0),
        ([24, 24], [], None, 0, 0),
        ([24, 24], ["a", "b"], None, 8, 0),
        ([24, 24], ["a", "b"], "private-prefix", 8, 8),
    ],
)
def test_cutoff_distinguishes_local_native_links_and_readback(
    linked_counts, owners, archive, expected_linked, expected_verified
):
    source = dict(
        endpoint="200m",
        instances=["host0", "host1"],
        checked_on_hosts_utc="now",
        tag="native1",
        active_pointer_sha256="pointer",
        off_fleet_step1_shards_verified=0,
        post_cutoff_step1_storage_grant=None,
        sft_fresh_start=dict(
            fingerprint="trained-parent", rl_optimizer_updates_restored=0
        ),
    )
    midpoint = dict(
        private_control_pointer_sha256="ptr8",
        private_owner_sha256=owners,
        private_files_linked=linked_counts,
        private_native=archive,
    )
    state = dict(
        endpoint="200m",
        instances=source["instances"],
        recoverable_update=8 if any(linked_counts) else 1,
        milestones={"8": midpoint},
    )
    status = recovery_scope(state, source)
    assert status["last_observed_on_host_native_update"] == state["recoverable_update"]
    assert (
        status["highest_private_native_update_with_all_shards_linked"]
        == expected_linked
    )
    assert status["highest_private_native_update_fully_read_back"] == expected_verified
    assert (
        status["fresh_start_if_no_verified_native_survives"][
            "rl_optimizer_updates_restored"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="different run"):
        recovery_scope({**state, "instances": ["other", "host1"]}, source)
