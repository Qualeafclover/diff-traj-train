from pytorch_lightning import callbacks


def pl_callback(name, *args, **kwargs):
    return getattr(callbacks, name)(*args, **kwargs)
