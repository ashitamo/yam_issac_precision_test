import json,os,signal,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from tools.run_policy_rollouts import terminate_worker_group
class CleanupTests(unittest.TestCase):
 def test_wrapper_exit_does_not_leave_sigterm_ignoring_child_alive(self):
  with tempfile.TemporaryDirectory() as tmp:
   pidfile=Path(tmp)/'child.pid';ready=Path(tmp)/'ready'
   childcode="import os,signal,time;from pathlib import Path;signal.signal(signal.SIGTERM,signal.SIG_IGN);Path("+repr(str(ready))+").write_text('ready');time.sleep(120)"
   wrapper="import subprocess,sys,time;from pathlib import Path;p=subprocess.Popen([sys.executable,'-c',"+repr(childcode)+"]);Path("+repr(str(pidfile))+").write_text(str(p.pid));p.wait()"
   p=subprocess.Popen([sys.executable,'-c',wrapper],start_new_session=True)
   try:
    deadline=time.monotonic()+5
    while not ready.exists():
     if time.monotonic()>deadline:raise RuntimeError('Fixture did not start')
     time.sleep(.01)
    child=int(pidfile.read_text());self.assertTrue(terminate_worker_group(p,grace_seconds=.2));deadline=time.monotonic()+3
    while Path(f'/proc/{child}/stat').exists():
     if Path(f'/proc/{child}/stat').read_text().split()[2]=='Z':break
     if time.monotonic()>deadline:self.fail('Descendant survived group termination')
     time.sleep(.02)
    self.assertIsNotNone(p.returncode)
   finally:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait()
 def test_already_exited_wrapper_is_safe(self):
  p=subprocess.Popen([sys.executable,'-c','pass'],start_new_session=True);p.wait()
  self.assertFalse(terminate_worker_group(p,grace_seconds=0.))
