import subprocess
import tempfile
import os
import textwrap
import uuid
import sys
import shutil

try:
    import resource
except Exception:
    resource = None


def _set_limits():
    if resource is None:
        return
    # Limit CPU time (seconds)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    # Limit memory (bytes) - e.g. 512MB
    mem = 512 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))


def run_code_with_tests(code: str, tests: str, timeout=5):
    """
    code: the user-generated code (string). Expected to define the function(s) the tests call.
    tests: python code string that imports/execs that code and runs asserts. Example tests should not require network.

    Returns: (passed_count, total_count, out, err)
    """
    tmpdir = tempfile.mkdtemp(prefix='grpo_sandbox_')
    try:
        pyfile = os.path.join(tmpdir, 'submission.py')
        with open(pyfile, 'w') as f:
            f.write(code)

        testfile = os.path.join(tmpdir, 'run_tests.py')
        # Wrap tests so we import submission.py safely
        runner = textwrap.dedent(f"""
        import sys
        import importlib.util
        spec = importlib.util.spec_from_file_location('submission', '{pyfile}')
        submission = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(submission)

        passed = 0
        total = 0

        try:
            {tests}
        except Exception as e:
            print('TEST_EXCEPTION', e)
            raise
        print('PASSED', passed, 'TOTAL', total)
        """)
        with open(testfile, 'w') as f:
            f.write(runner)

        # Run in subprocess
        cmd = [sys.executable, '-u', testfile]
        preexec = None
        if hasattr(os, 'fork') and resource is not None:
            def preexec_fn():
                _set_limits()
            preexec = preexec_fn

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, preexec_fn=preexec)
        out = proc.stdout.decode('utf-8', errors='ignore')
        err = proc.stderr.decode('utf-8', errors='ignore')
        # parse PASSED TOTAL
        passed = 0
        total = 0
        for line in out.splitlines():
            if line.startswith('PASSED'):
                parts = line.strip().split()
                try:
                    passed = int(parts[1])
                    total = int(parts[3])
                except:
                    pass
        return passed, total, out, err
    except subprocess.TimeoutExpired:
        return 0, 0, '', 'TIMEOUT'
    except Exception as e:
        return 0, 0, '', str(e)
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass