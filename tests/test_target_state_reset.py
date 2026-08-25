from transfer_sink.conditions import assert_fresh_target_state, initialize_target_agent


def test_every_condition_starts_with_fresh_non_network_state(fake_config, source_checkpoint):
    initial_alphas = []
    for condition in ("scratch", "carry_all", "carry_actor_reset_critic"):
        checkpoint = None if condition == "scratch" else source_checkpoint
        initialized = initialize_target_agent(condition, checkpoint, 0, fake_config)
        assert_fresh_target_state(initialized)
        assert initialized.replay_buffer.n_transitions_stored == 0
        assert initialized.actor_optimizer.state == {}
        assert initialized.q1_optimizer.state == {}
        assert initialized.q2_optimizer.state == {}
        assert initialized.entropy_optimizer.state == {}
        assert initialized.training_step == 0
        initial_alphas.append(initialized.log_alpha.detach().clone())
    assert all(alpha.equal(initial_alphas[0]) for alpha in initial_alphas[1:])
