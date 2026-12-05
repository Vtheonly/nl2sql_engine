"""One training/evaluation CLI for the canonical shared-encoder V2 engine."""
import argparse
import json
from nl2sql.colab import create_pipeline
from nl2sql.v2.runtime import V2Engine
from nl2sql.db.introspect import SchemaBundle
from nl2sql.utils.logging import ResourceMonitor


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operation',choices=['prepare','train','evaluate','infer'],default='train')
    parser.add_argument('--components',choices=['parser','verifier','calibration','all'],default='all')
    parser.add_argument('--mode',choices=['full','cpu_debug'],default='full')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--work-dir',default='./workspace')
    parser.add_argument('--run-name',default='structured_v2')
    parser.add_argument('--repo-id');parser.add_argument('--encoder')
    parser.add_argument('--max-samples','--eval-max-samples',dest='max_samples',type=int)
    parser.add_argument('--local-only',action='store_true')
    parser.add_argument('--persist-raw',action='store_true')
    parser.add_argument('--without-compositional-data',action='store_true',help='Evaluate only the original benchmark splits')
    parser.add_argument('--model');parser.add_argument('--schema');parser.add_argument('--question')
    args=parser.parse_args(argv)
    if args.epochs<1 or (args.max_samples is not None and args.max_samples<1):
        parser.error('epochs and sample limit must be positive')
    if args.operation=='infer':
        if not all([args.model,args.schema,args.question]):parser.error('infer requires --model --schema --question')
        engine=V2Engine.from_pretrained(args.model)
        schema=SchemaBundle.load(args.schema);engine.register_schema(schema)
        print(json.dumps(engine.answer(schema.db_id,args.question),indent=2));return
    settings={'operation':args.operation,'components':args.components,'mode':args.mode,'epochs':args.epochs,
              'work_dir':args.work_dir,'run_name':args.run_name,'repo_id':args.repo_id,
              'hub_enabled':not args.local_only,'persist_raw':args.persist_raw}
    if args.encoder:settings['models']={'encoder_model_id':args.encoder}
    settings['data']={'use_compositional_data':not args.without_compositional_data}
    if args.max_samples:settings['data']['max_samples_per_split']=args.max_samples
    with ResourceMonitor(30):
        pipeline=create_pipeline(settings)
        print(json.dumps(pipeline.prepare_data(),indent=2),flush=True)
        if args.operation in ('prepare','train'):
            print(json.dumps(pipeline.train('prepare' if args.operation=='prepare' else args.components),indent=2),flush=True)
        elif args.operation=='evaluate':
            for split in ('val','test','compositional'):
                print(pipeline.evaluate(split,max_samples=args.max_samples).model_dump_json(indent=2),flush=True)
        print('Synchronized storage:',pipeline.push_artifacts(),flush=True)
