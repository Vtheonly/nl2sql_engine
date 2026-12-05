from nl2sql.training.checkpoint import CheckpointManager
__all__=["CheckpointManager","NL2SQLTrainer"]


def __getattr__(name):
    if name=='NL2SQLTrainer':
        from nl2sql.v2.training import V2Trainer
        return V2Trainer
    raise AttributeError(name)
