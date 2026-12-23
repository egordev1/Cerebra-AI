"""Synthetic transport-stall test; real HTTP delay covered in gateway_test.py."""
import concurrent.futures, threading, time
from auth_server import APIError
from model_gateway import Endpoint, Gateway
checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name);print('PASS',name)
def main():
    token='synthetic_dummy_token_never_a_real_secret';ep=Endpoint('http://127.0.0.1:1234',token,'0'*64)
    check('endpoint repr never contains token',token not in repr(ep))
    gw=Gateway({'lumina':ep},timeout=.25)
    release=threading.Event();started=threading.Condition();counts=[0,0];lock=threading.Lock()
    def blocking(*args):
        with started:counts[0]+=1;started.notify_all()
        release.wait(5);return 'late dummy result'
    def charge():
        with lock:counts[1]+=1
    gw._forward=blocking
    def send():
        start=time.monotonic()
        try:gw.forward(('lumina',ep,b'{}'),'dummy',charge=charge);return 200,time.monotonic()-start
        except APIError as e:return e.status,time.monotonic()-start
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            fs=[pool.submit(send) for _ in range(4)]
            with started:assert started.wait_for(lambda:counts[0]==4,timeout=2)
            status,elapsed=send();check('fifth request denied without extra charge',status==503 and counts[1]==4)
            results=[f.result(timeout=2) for f in fs];check('four transport stalls return HTTP504 at client deadline',all(s==504 and t<.7 for s,t in results))
            check('timed-out workers retain slots; no runaway threads',send()[0]==503 and counts[1]==4)
        release.set()
        until=time.monotonic()+2
        while time.monotonic()<until:
            if gw.upstream_slots.acquire(blocking=False):gw.upstream_slots.release();break
            time.sleep(.01)
        check('slots recovered when workers exit',send()[0]==200)
        # Denied DB authorization must not start any transport or burn a slot.
        old=counts[0]
        try:gw.forward(('lumina',ep,b'{}'),'dummy',charge=lambda:(_ for _ in ()).throw(APIError(401,'denied')));denied=False
        except APIError as e:denied=e.status==401
        check('charge revalidation failure no dispatch',denied and counts[0]==old)
    finally:release.set()
    print('TOTAL',len(checks),'/',len(checks))
if __name__=='__main__':main()
