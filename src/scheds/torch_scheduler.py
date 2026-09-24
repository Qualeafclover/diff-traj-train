import torch


def torch_scheduler(name, optimizer, *args, **kwargs):
    if "schedulers" in kwargs:
        kwargs["schedulers"] = [
            torch_scheduler(
                sched["name"],
                optimizer,
                **sched["params"]
            ) for sched in kwargs["schedulers"]
        ]
    return getattr(torch.optim.lr_scheduler, name)(
        optimizer=optimizer,
        *args, **kwargs
    )
