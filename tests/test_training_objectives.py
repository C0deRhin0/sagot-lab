import pytest


@pytest.mark.gpu
def test_padding_is_excluded_and_section_decision_is_scored_directly():
    import mlx.core as mx
    from qlora_support.training import assistant_loss, leaf_code_loss

    batch = mx.array([[0, 1, 2, 0, 0]])
    lengths = mx.array([[1, 3]])

    def model(_):
        return mx.array([[[0.0, 12.0, 0.0], [0.0, 0.0, 12.0], [0.0, 0.0, 12.0], [0.0, 0.0, 12.0]]])

    loss, tokens = assistant_loss(model, batch, lengths)
    assert int(tokens) == 2 and float(loss) < 0.001
    loss, tokens = leaf_code_loss(model, batch, lengths, [1, 2])
    assert int(tokens) == 1 and float(loss) < 0.001
    changed = mx.array([[0, 2, 2, 0, 0]])
    wrong, _ = leaf_code_loss(model, changed, lengths, [1, 2])
    assert float(wrong) > 10
