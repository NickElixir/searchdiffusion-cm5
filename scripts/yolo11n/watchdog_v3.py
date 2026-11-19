"""Versioned cleanup/RPC support copied unchanged from archived watchdog_v2."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

RPC_LIMIT = .05
PERIOD = .05
MAX_AGE = .1
TIMEOUT = 120.


class Abort(Exception):
    pass


def sensor():
    started = time.monotonic()
    try:
        temp = float(Path("/sys/class/thermal/thermal_zone0/temp").read_text())/1000
        if not math.isfinite(temp) or not 0 <= temp <= 200:
            temp = None
    except (OSError, ValueError):
        temp = None
    try:
        throttle = int(Path("/sys/devices/platform/soc/soc:firmware/get_throttled").read_text().strip(), 0)
        if throttle < 0:
            throttle = None
    except (OSError, ValueError):
        throttle = None
    return {"temperature_c": temp, "throttled_raw": throttle,
            "sample_started": started, "power_status": "unknown"}


def worker(kind, directory):
    # Блокирующие sensor/file операции изолированы ОТ supervisor.
    if kind == "logger":
        with (directory/"telemetry.jsonl").open("x") as output:
            for line in sys.stdin:
                record = json.loads(line)
                output.write(json.dumps(record, ensure_ascii=False)+"\n")
                output.flush()
                print('{"ack":true}', flush=True)
    else:
        for _line in sys.stdin:
            print(json.dumps(sensor(), allow_nan=False), flush=True)


def stop_owned(proc):
    # Никогда poll()/wait() до kill: leader удерживается WNOWAIT.
    if os.getpgid(proc.pid) != proc.pid:
        raise Abort("неверный PGID собственного child")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
    return proc.wait(timeout=2)


def done(proc):
    return os.waitid(os.P_PID, proc.pid, os.WEXITED|os.WNOHANG|os.WNOWAIT) is not None


class RPC:
    def __init__(self, proc):
        self.proc = proc
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(proc.stdout.fileno(), False)

    def call(self, record, timeout=RPC_LIMIT):
        payload = (json.dumps(record, allow_nan=False)+"\n").encode()
        if len(payload) > 4096:
            raise Abort("слишком большой RPC record")
        deadline = time.monotonic()+min(RPC_LIMIT,timeout)
        try:
            # Запрос <= PIPE_BUF: nonblocking pipe write атомарен либо EAGAIN.
            if os.write(self.proc.stdin.fileno(), payload) != len(payload):
                raise Abort("неполная RPC запись")
            data = b""
            while True:
                left = deadline-time.monotonic()
                if left <= 0 or not select.select([self.proc.stdout], [], [], max(0,left))[0]:
                    raise Abort("RPC timeout")
                block = os.read(self.proc.stdout.fileno(), 4096)
                if not block:
                    raise Abort("worker EOF")
                data += block
                if len(data)>4096:
                    raise Abort("слишком большой RPC ответ")
                if b"\n" in data:
                    if time.monotonic() >= deadline:
                        raise Abort("RPC timeout")
                    return json.loads(data)
        except (OSError, ValueError) as error:
            raise Abort(f"RPC недоступен: {error}") from error


def check(reading, now, preflight):
    age = now-reading["sample_started"]
    temp = reading["temperature_c"]
    if not math.isfinite(age) or not 0 <= age <= MAX_AGE:
        raise Abort("stale telemetry")
    if temp is None or not math.isfinite(temp) or temp < 0:
        raise Abort("температура недоступна")
    if temp >= (75 if preflight else 85):
        raise Abort("температурный порог")
    if reading["throttled_raw"] not in (None, 0):
        raise Abort("throttle/power предупреждение")


def supervise(command, directory, *, spawn=subprocess.Popen, rpc_factory=RPC,
              clock=time.monotonic, sleep=time.sleep, finished=done,
              terminate=stop_owned, cancelled=lambda:False):
    directory.mkdir(parents=True, exist_ok=False)
    start = clock()
    state = {"status":"aborted", "reason":"не завершено", "command":command,
             "wrapper_pid":os.getpid(), "wrapper_start_ticks":Path("/proc/self/stat").read_text().split()[21],
             "wrapper_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "cwd":str(Path.cwd()), "python":sys.version, "argv":sys.argv,
             "rpc_limit_seconds":RPC_LIMIT, "max_sample_age_seconds":MAX_AGE,
             "period_seconds":PERIOD, "deadline_seconds":TIMEOUT,
             "power_observability":"unknown; нулевой sysfs не гарантирует отсутствие power проблем"}
    # Это metadata ДО child: блокировка storage здесь не оставляет model child.
    with (directory/"identity.json").open("x") as out:
        json.dump(state,out,ensure_ascii=False)
    children = []
    model = None
    def deadline():
        if cancelled():
            raise Abort("сигнал отмены")
        if clock()-start >= TIMEOUT:
            raise Abort("deadline 120s")
    try:
        with (directory/"child.stdout").open("x") as stdout, \
             (directory/"child.stderr").open("x") as stderr:
            def make_worker(kind):
                proc = spawn([sys.executable,str(Path(__file__).resolve()),
                              "--worker",kind,"--output",str(directory)],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,
                             start_new_session=True,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
                children.append(proc)
                return rpc_factory(proc)
            sensor_rpc = make_worker("sensor")
            logger_rpc = make_worker("logger")
            def observe(preflight):
                deadline()
                reading = sensor_rpc.call({},timeout=min(RPC_LIMIT,TIMEOUT-(clock()-start)))
                now = clock()
                state["last_telemetry"] = reading
                # При опасном sensor значении сначала отмена, не ожидание logger.
                check(reading,now,preflight)
                if logger_rpc.call({"elapsed":now-start, "preflight":preflight, **reading},
                                   timeout=min(RPC_LIMIT,max(0,TIMEOUT-(clock()-start)))) != {"ack":True}:
                    raise Abort("logger не подтвердил запись")
                deadline()
            observe(True)
            # Deadline/cancel проверяется непосредственно ПЕРЕД spawn.
            deadline()
            model = spawn(command,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                          start_new_session=True,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
            children.append(model)
            state["child_pid"] = model.pid
            while True:
                observe(False)
                if finished(model):
                    code = terminate(model)
                    children.remove(model)
                    state["returncode"] = code
                    if code:
                        raise Abort("child завершён с ошибкой")
                    state.update(status="completed_unreviewed",reason="НЕ scientific PASS")
                    break
                sleep(min(PERIOD,max(0,TIMEOUT-(clock()-start))))
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="aborted",reason=str(error) or type(error).__name__)
    finally:
        # Вначале model, потом workers: storage не задерживает его отмену.
        cleanup = []
        for proc in reversed(children):
            try:
                terminate(proc)
            except Exception as error:
                cleanup.append(str(error))
        if cleanup:
            state.update(status="aborted",cleanup_errors=cleanup)
        state["elapsed"] = clock()-start
        # Только ПОСЛЕ остановки child допускается блокирующая запись статуса.
        with (directory/"status.json").open("x") as out:
            json.dump(state,out,indent=2,ensure_ascii=False)
    return 0 if state["status"]=="completed_unreviewed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("sensor","logger"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker,args.output)
        return 0
    command = args.command[1:] if args.command[:1]==["--"] else args.command
    if not command:
        parser.error("нет команды")
    requested = []
    def cancel(signum,_frame):
        requested.append(signum)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,cancel)
    return supervise(command,args.output,cancelled=lambda:bool(requested))


if __name__ == "__main__":
    sys.exit(main())
