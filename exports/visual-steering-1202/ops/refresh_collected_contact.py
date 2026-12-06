"""Regenerate sampled parquet files after changing shared, recorded-action point semantics."""
import argparse
import concurrent.futures
import json
from random_collected_review import OUT,read,process


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='*')
    flags=parser.parse_args()
    rows=[r for name in ('draw.json','followup-draw.json','contact-audit-draw.json','repeated-scan-review.json') if (OUT/name).exists()
          for r in read(OUT/name)['draw'] if not flags.tasks or r['task'] in flags.tasks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(process,r):r for r in rows}
        for job in concurrent.futures.as_completed(jobs):
            r=jobs[job]
            try: print(json.dumps(job.result(),ensure_ascii=False),flush=True)
            except Exception as exc: print(json.dumps(dict(name=r['name'],error=str(exc))),flush=True)


if __name__=='__main__':main()
