"""Linux launcher and resume integration checks, offline, no user credentials."""
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import tempfile
import time
import unittest
import storage as st


class Checks(unittest.TestCase):
    def test_safe_path(self):
        env = dict(os.environ, PYTHONSAFEPATH="1")
        env.pop("PYTHONPATH", None)
        root = Path(__file__).resolve().parents[1]
        output = sp.check_output(["bash", root/"tools/molab.sh", "check-imports"],
                                 cwd=root.parent, env=env, text=True)
        self.assertIn(str(root/"tools/storage.py"), output)

    def test_large_run_guard(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"logs/coco/large-47m-01.lock"
            path.parent.mkdir(parents=True)
            with path.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                res = sp.run(["bash","tools/molab.sh","all","coco","base-7m-01"],
                             cwd=Path(__file__).resolve().parents[1],
                             env=dict(os.environ,SC_HOME=tmp),capture_output=True,text=True)
                self.assertIn("still active",res.stderr)
                self.assertFalse((path.parent/"base-7m-01.log").exists())

    def test_probe_exclusion(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"logs/coco/base-7m-01.lock"
            path.parent.mkdir(parents=True)
            with path.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                for name in ("probe-7m-01", "contrast-7m-01", "joint-7m-01", "decompose-7m-01", "decompose-ft-7m-01", "decompose-ft-7m-02", "crossed-7m-01", "ema-7m-01", "leftjoin-7m-01"):
                    res = sp.run(["bash","tools/molab.sh","all","coco",name],
                                 cwd=Path(__file__).resolve().parents[1],
                                 env=dict(os.environ,SC_HOME=tmp),capture_output=True,text=True)
                    self.assertIn("still active",res.stderr)
                    self.assertFalse((path.parent/(name+".log")).exists())

    def test_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder/"train.log"
            flag = folder/"release"
            script = ("from launch import follow;from pathlib import Path;import sys;"
                      "sys.exit(follow(sys.argv[2:],Path(sys.argv[1])))")
            cmd = [sys.executable,"-c",script,str(out),"bash","-c",
                   f"echo started; while ! test -e {flag}; do sleep 0.1; done; echo finished"]
            kwargs = dict(start_new_session=True,cwd=Path(__file__).parent,
                          stdout=sp.PIPE,stderr=sp.STDOUT)
            first = sp.Popen(cmd,**kwargs)
            try:
                for _ in range(60):
                    if out.exists() and 'started' in out.read_text():
                        break
                    time.sleep(.1)
                self.assertIn('started',out.read_text())
                os.killpg(first.pid,signal.SIGINT)
                first.communicate(timeout=4)
                again = sp.Popen(cmd,**kwargs)
                time.sleep(.5)
                flag.touch()
                self.assertIn(b'already running',again.communicate(timeout=6)[0])
                self.assertEqual(out.read_text().count("started"),1)
                self.assertIn("finished",out.read_text())
                result = sp.run(cmd[:-1]+["echo broken >&2; exit 5"],timeout=5,**kwargs)
                self.assertEqual(result.returncode,5)
                self.assertIn("broken",out.read_text())
            finally:
                flag.touch()

    def test_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            st.HOME = Path(tmp)/"local"
            st.REMOTE = tmp+"/remote/"
            a = st.Run("toy")
            self.assertFalse(a.state or a.completed)
            prev = {}
            for i in (1,2,3):
                latest = f"resume-{i:02}.pt"
                best = f"best-{min(i,2):02}.pt"
                for f in (latest,best):
                    (a.path/f).write_text(f)
                state = dict(epoch=i,sha=st.SHA,best_epoch=min(i,2),
                             best=[best,st.digest(a.path/best)],latest=[latest,st.digest(a.path/latest)])
                a.backup(state,prev)
                prev = state
            st.HOME = Path(tmp)/"new"
            b = st.Run("toy")
            self.assertEqual(b.state,state)
            self.assertEqual(len(list(Path(b.remote).glob("*.pt"))),2)
            st.write(b.path/"COMPLETE.json",{"sha":st.SHA})
            b.metadata()
            st.HOME = Path(tmp)/"third"
            self.assertTrue(st.Run("toy").completed)


if __name__=="__main__":
    unittest.main()
