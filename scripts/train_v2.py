"""V2 stage-selective, resumable Colab/CPU pipeline and schema-only inference."""
import argparse
import json
from nl2sql.colab import create_pipeline
from nl2sql.v2.facade import V2Pipeline
from nl2sql.v2.runtime import V2Engine
from nl2sql.db.introspect import SchemaBundle
from nl2sql.utils.logging import ResourceMonitor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation',choices=['prepare','train','evaluate','infer'],default='train')
    p.add_argument('--components',choices=['parser','verifier','calibration','all'],default='parser')
    p.add_argument('--mode',choices=['full','cpu_debug'],default='cpu_debug')
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--work-dir',default='./workspace')
    p.add_argument('--run-name',default='structured_v2');p.add_argument('--repo-id')
    p.add_argument('--encoder');p.add_argument('--max-samples',type=int)
    p.add_argument('--local-only',action='store_true')
    p.add_argument('--model');p.add_argument('--schema');p.add_argument('--question')
    args=p.parse_args()
    if args.operation=='infer':
        if not all([args.model,args.schema,args.question]):p.error('infer requires --model --schema --question')
        engine=V2Engine.from_pretrained(args.model)
        schema=SchemaBundle.load(args.schema);engine.register_schema(schema)
        print(json.dumps(engine.answer(schema.db_id,args.question),indent=2));return
    settings={'architecture':'v2','mode':args.mode,'epochs':args.epochs,'work_dir':args.work_dir,
              'run_name':args.run_name,'repo_id':args.repo_id,'hub_enabled':not args.local_only}
    if args.encoder:settings['models']={'linker_model_id':args.encoder}
    if args.max_samples:settings['data']={'max_samples_per_split':args.max_samples}
    with ResourceMonitor(30):
        pipeline=V2Pipeline(create_pipeline(settings),settings)
        print(json.dumps(pipeline.prepare_data(),indent=2),flush=True)
        if args.operation in ('prepare','train'):
            print(json.dumps(pipeline.train('prepare' if args.operation=='prepare' else args.components),indent=2),flush=True)
        elif args.operation=='evaluate':
            for split in ('val','test'):
                print(pipeline.evaluate(split,max_samples=args.max_samples).model_dump_json(indent=2),flush=True)
        print('Synchronized storage:',pipeline.push_artifacts(),flush=True)


if __name__=='__main__':main()
