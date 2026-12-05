"""Real benchmark CPU smoke through the same canonical V2 pipeline."""
from nl2sql.cli import main
if __name__=='__main__':
    common=['--mode','cpu_debug','--epochs','1','--max-samples','16',
            '--encoder','prajjwal1/bert-tiny','--local-only',
            '--work-dir','workspace/cpu-smoke','--components','all']
    for operation in ('train','evaluate'):
        main([*common,'--operation',operation])
