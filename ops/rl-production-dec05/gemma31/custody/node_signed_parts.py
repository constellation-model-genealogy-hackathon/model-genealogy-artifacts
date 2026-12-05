"""Send preapproved signed weight-file parts directly to the Hub storage service."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

def put_parts(root):
    import requests
    from huggingface_hub.utils._lfs import SliceFileObj
    files={r['name']:r for r in json.loads((root/'inventory.json').read_bytes())['files']}
    batch=json.load(sys.stdin)
    def put(job):
        name=job['name'];row=files[name];assert job['oid']==row['sha256']
        path=root/name;size=path.stat().st_size;assert size==row['size']
        width=job['chunk_size'];urls=job['urls'];assert width>0 and len(urls)==(size+width-1)//width
        etags=[]
        with path.open('rb') as source, requests.Session() as client:
            for i,url in enumerate(urls):
                parts=urlsplit(url);assert parts.scheme=='https' and parts.hostname and not parts.username and not parts.password
                for attempt in range(3):
                    try:
                        with SliceFileObj(source,seek_from=i*width,read_limit=width) as chunk:
                            response=client.put(url,data=chunk,timeout=(20,180),allow_redirects=False)
                        if response.status_code!=200:raise RuntimeError('storage HTTP '+str(response.status_code))
                        tag=response.headers['ETag']
                        break
                    except Exception as err:
                        if attempt==2:raise RuntimeError('Upload failed for '+name+' part '+str(i+1)+': '+type(err).__name__) from None
                        time.sleep(2**attempt)
                etags.append({'partNumber':i+1,'etag':tag})
        return {'oid':job['oid'],'parts':etags}
    with ThreadPoolExecutor(8) as pool:return list(pool.map(put,batch))
