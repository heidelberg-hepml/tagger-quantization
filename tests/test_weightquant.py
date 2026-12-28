import hydra
import pytest

import experiments.logger
from experiments.tagging.experiment import TopTaggingExperiment


@pytest.mark.parametrize(
    "model_list",
    [
        ["model=tag_transformer"],
        ["model=tag_ParT"],
        ["model=tag_lgatr"],
        ["model=tag_slim"],
    ],
)
@pytest.mark.parametrize(
    "framesnet",
    [
        "identity",
        "learnedpd",
    ],
)
@pytest.mark.parametrize(
    "use,inout,q_fnet",
    [
        (False, None, None),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_weightquant_consistency(framesnet, model_list, use, inout, q_fnet):
    experiments.logger.LOGGER.disabled = True  # turn off logging
    if framesnet != "identity" and model_list[0] in ["model=tag_lgatr", "model=tag_slim"]:
        pytest.skip("L-GATr networks only support identity frames")

    # create experiment environment
    with hydra.initialize(config_path="../config_quick", version_base=None):
        overrides = [
            *model_list,
            f"model/framesnet={framesnet}",
            f"weightquant.use={use}",
            f"weightquant.inout={inout}",
            f"weightquant.framesnet={q_fnet}",
            "save=false",
            "gpus=0",
        ]
        cfg = hydra.compose(config_name="toptagging", overrides=overrides)
        exp = TopTaggingExperiment(cfg)
    exp._init()
    exp.init_physics()
    exp.init_model()
    exp.init_data()
    exp._init_dataloader()
    exp._init_loss()
    exp._init_optimizer()
    exp._init_scaler()

    data = next(iter(exp.train_loader))
    loss, _ = exp._batch_loss(data)
    exp.scaler.scale(loss).backward()  # populate gradients
    exp.optimizer.zero_grad()  # optimizer resets gradients

    # check that the optimizer sees all network parameters
    for name, param in exp.model.named_parameters():
        # print(name, param.shape)
        assert param.grad is None, f"Parameter {name} has gradient before backward."
