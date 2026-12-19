"""Lifecycle for SearchDiffusion on Jetson. Only Docker and the Python stdlib on host."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

LABEL = 'org.searchdiffusion.instance'
DET = 'searchdiffusion-orin:rc2-640'
BRIDGE = 'searchdiffusion-bridge:rc2-640'
CAMERA = DET
KEYS = 'laptop mug pot spoon bottle remote battery backpack charger cup'.split()
XML = Path('cyclonedds.xml').resolve()
HUMBLE = 'source /opt/ros/humble/setup.bash; '


class Failure(Exception):
    pass


def docker(*args, stdin=None, timeout=30, allow_error=False):
    p = subprocess.run(['docker', *args], input=stdin, text=True, capture_output=True,
                       timeout=timeout, errors='replace')
    if not allow_error and p.returncode:
        raise Failure((p.stderr or p.stdout or 'Docker command failed').strip()[-1500:])
    return p


def inspect(name):
    result = docker('container', 'inspect', name, allow_error=True)
    if result.returncode:
        if 'No such' in result.stderr:
            return None
        raise Failure(result.stderr.strip())
    return json.loads(result.stdout)[0]


def owned(c, name):
    return c and (c['Config'].get('Labels') or {}).get(LABEL) == name


def running(c):
    return c and c['State']['Status'] == 'running'


def target_from_log(c):
    if not running(c):
        return None
    logs = docker('logs', '--since', c['State']['StartedAt'], '--tail', '2000', c['Id'])
    matches = re.findall(r'Target (\w+)(?:,|\s|$)', logs.stderr)
    return matches[-1] if matches else None


def require_image(image):
    if docker('image', 'inspect', '-f', '{{.Id}}', image, allow_error=True).returncode:
        raise Failure(f'Missing local image {image}. Load the image or run ./build.sh first.')


def camera_options():
    # Bind just the UVC color node. Do not claim USB or detach the kernel driver.
    nodes = [p for p in Path('/sys/class/video4linux').glob('video*')
             if (p/'device/interface').exists() and (p/'index').read_text().strip() == '0'
             and '455' in (p/'device/interface').read_text()
             and 'RGB' in (p/'device/interface').read_text()]
    if len(nodes) != 1:
        raise Failure('Expected one D455 RGB interface. Check lsusb and /dev/video* on the ground.')
    path = Path('/dev') / nodes[0].name
    if not path.is_char_device() or not Path('rgb.py').is_file():
        raise Failure('Missing RGB device or rgb.py.')
    if running(inspect('ros2_container')):
        raise Failure('Stock ROS container is active but no RGB. Check its D455 driver first.')
    if subprocess.run(['fuser', path], capture_output=True).returncode == 0:
        raise Failure('D455 is busy. No second camera driver started.')
    processes = subprocess.check_output(['ps', '-e', '-o', 'comm='], text=True)
    if any(line.startswith('realsense2_came') for line in processes.splitlines()):
        raise Failure('RealSense driver present. Check its domain and RGB topic.')
    return ['--rm', '--device', f'{path}:/dev/video0',
            '-v', f'{Path("rgb.py").resolve()}:/opt/rc2/rgb.py:ro']


class Stack:
    def __init__(self):
        cfg = {}
        for line in Path('drone.env').read_text().splitlines():
            if line.strip() and not line.lstrip().startswith('#'):
                k, _, v = line.partition('=')
                cfg[k.strip()] = v.strip()
        self.id = cfg.get('SD_DRONE', '')
        self.on = cfg.get('SD_ONBOARD', '')
        self.station = cfg.get('SD_STATION', '')
        if not (re.fullmatch('[a-zA-Z][a-zA-Z0-9_]*', self.id) and self.on.isdigit()
                and str(int(self.on)) == self.on and 0 <= int(self.on) <= 232
                and self.station == '200' and self.on != self.station):
            raise Failure('Invalid vehicle or domain IDs in drone.env')
        self.net = 'host'
        if os.getenv('SD_TEST_CONTAINER'):
            anchor = inspect(os.environ['SD_TEST_CONTAINER'])
            if not running(anchor) or anchor['HostConfig']['NetworkMode'] != 'none':
                raise Failure('Expected an isolated running test container')
            self.net = 'container:' + anchor['Id']
        self.det = 'sd640-' + self.id
        self.bridge = 'sd640-bridge-' + self.id
        self.cam = 'sd640-rgb-' + self.id
        self.images = {self.det: DET, self.bridge: BRIDGE, self.cam: CAMERA}
        self.ns = '/' + self.id + '/searchdiffusion'
        self.opts = ['--network', self.net, '--pull', 'never',
                     '-e', 'RMW_IMPLEMENTATION=rmw_cyclonedds_cpp',
                     '-e', 'CYCLONEDDS_URI=file:///opt/rc2/cyclonedds.xml',
                     '-v', f'{XML}:/opt/rc2/cyclonedds.xml:ro']
        self.started = []

    def get(self, name):
        c = inspect(name)
        if c and (not owned(c, name) or c['Config']['Image'] != self.images[name]):
            raise Failure(f'Name conflict: {name} is not managed by this release. Left untouched.')
        return c

    def probe(self, mode, duration=1, timeout=6):
        domain = self.on if mode in ('rgb', 'onboard') else self.station
        result = docker('run', '--rm', '-i', *self.opts, '-e', 'ROS_DOMAIN_ID=' + domain,
                        '--entrypoint', 'bash', BRIDGE, '--noprofile', '--norc', '-ec',
                        HUMBLE + 'exec python3 - "$@"', 'probe', mode, self.ns,
                        str(duration), str(timeout), stdin=Path('probe.py').read_text(),
                        timeout=timeout+20, allow_error=True)
        print(f'Domain {domain}: {result.stdout.strip()}', flush=True)
        if result.returncode and result.stderr:
            print(result.stderr[-700:], file=sys.stderr)
        if result.returncode == 2 and 'No RGB publisher' not in result.stdout:
            raise Failure('Camera probe failed')
        return result.returncode

    def stop_one(self, name, expected=None):
        c = self.get(name)
        if c and (not expected or c['Id'] == expected) and c['State']['Status'] != 'exited':
            docker('stop', '-t', '12', c['Id'])
            print('Stopped', name)

    def stop(self):
        problems = []
        for name in (self.bridge, self.det, self.cam):
            try:
                self.stop_one(name)
            except (Failure, subprocess.TimeoutExpired) as e:
                problems.append(str(e))
        if problems:
            raise Failure('\n'.join(problems))
        print('SearchDiffusion stopped. External camera and stock bridge untouched.')

    def ensure(self, name, options, args):
        c = self.get(name)
        if running(c):
            print('Using', name)
            return
        if c:
            docker('start', c['Id'])
            cid = c['Id']
        else:
            cid = docker('run', '-d', '--init', '--name', name, '--label', f'{LABEL}={name}',
                         *self.opts, *options, self.images[name], *args).stdout.strip()
        self.started.append((name, cid))
        print('Started', name, flush=True)

    def select(self, key):
        c = self.get(self.det)
        if not running(c) or not running(self.get(self.bridge)):
            raise Failure('Use ./sd start first.')
        since = docker('logs', '--timestamps', '--tail', '1', c['Id'])
        last = (since.stderr or since.stdout).split()
        cmd = HUMBLE + 'exec timeout 15 ros2 topic pub --once "$1/target" std_msgs/msg/String "{data: $2}"'
        docker('exec', '-e', 'ROS_DOMAIN_ID='+self.station, self.bridge,
               'bash', '--noprofile', '--norc', '-ec', cmd, 'sd', self.ns, key)
        marker = 'Target stopped' if key == 'stop' else f'Target {key},'
        for _ in range(12):
            logs = docker('logs', '--timestamps', '--since',
                          last[0] if last else c['State']['StartedAt'], c['Id'])
            if any(marker in line and (not last or not line.startswith(last[0]))
                   for line in logs.stderr.splitlines()):
                print('Confirmed target:', key)
                return
            time.sleep(.3)
        raise Failure(f'No detector acknowledgement for {key}. Check ./sd logs.')

    def validate(self, name, c):
        if not c:
            return
        cfg = c['Config']
        env = dict(s.split('=', 1) for s in cfg['Env'] if '=' in s)
        match = (c['HostConfig']['NetworkMode'] == self.net and
                 any(m['Source'] == str(XML) and m['Destination'] == '/opt/rc2/cyclonedds.xml'
                     for m in c['Mounts']))
        if name == self.bridge:
            match &= cfg['Cmd'][:3] == [self.id, self.on, self.station]
        else:
            match &= env.get('ROS_DOMAIN_ID') == self.on
        if name == self.det:
            match &= env.get('SD_DRONE') == self.id and c['HostConfig']['Runtime'] == 'nvidia'
        if not match or c['State']['Status'] not in ('running', 'exited', 'created'):
            raise Failure(f'Check existing settings for {name}. No automatic change of domains or network.')

    def start(self, key, video):
        for name in self.images:
            self.validate(name, self.get(name))
        for old in ('sd-rc2', 'sd-bridge-'+self.id):
            if running(inspect(old)):
                raise Failure(f'Conflicting process in {old}. Left untouched.')
        require_image(DET)
        require_image(BRIDGE)
        if 'nvidia' not in json.loads(docker('info', '--format', '{{json .Runtimes}}').stdout):
            raise Failure('Missing NVIDIA runtime.')
        rgb = self.probe('rgb', timeout=4)
        if rgb == 2 and not self.get(self.cam):
            require_image(CAMERA)
            self.ensure(self.cam, [*camera_options(), '-e', 'ROS_DOMAIN_ID='+self.on],
                        ['python3', '-u', '/opt/rc2/rgb.py'])
            rgb = self.probe('rgb', timeout=38)
        if rgb:
            raise Failure('No healthy RGB stream. No duplicate driver started.')
        bridge = self.get(self.bridge)
        if bridge and ('--debug-image' in bridge['Config']['Cmd']) != video:
            # Only replace our disposable relay when explicitly changing video mode.
            self.stop_one(self.bridge)
            docker('rm', bridge['Id'])
        self.ensure(self.det, ['--runtime', 'nvidia', '-e', 'SD_DRONE='+self.id,
                               '-e', 'SD_EXPECT_DOMAIN='+self.on, '-e', 'ROS_DOMAIN_ID='+self.on,
                               '-e', 'SD_TARGET='+key], [])
        self.ensure(self.bridge, [], [self.id, self.on, self.station]+(['--debug-image'] if video else []))
        for _ in range(95):
            c = self.get(self.det)
            if not running(c) or not running(self.get(self.bridge)):
                raise Failure('Container exited. Check ./sd logs.')
            if target_from_log(c):
                break
            time.sleep(1)
        else:
            raise Failure('Detector initialization timeout.')
        if target_from_log(c) != key:
            self.select(key)
        if self.probe('video' if video else 'detections', duration=2, timeout=30):
            raise Failure('No fresh output in station domain. Check ./sd logs.')
        print(f'READY {self.id}: {key}, 640 px, {self.on} -> {self.station}')
        if video:
            print(self.ns+'/image_annotated')

    def status(self, detailed=False):
        for name in self.images:
            c = self.get(name)
            print(name, c['State']['Status'] if c else 'absent')
        det, bridge = self.get(self.det), self.get(self.bridge)
        if not running(det) and not running(bridge) and not running(self.get(self.cam)):
            print('STOPPED')
            return 0
        key = target_from_log(det)
        print('Target:', key or 'unknown')
        if not running(det) or not running(bridge):
            raise Failure('Incomplete stack. Use ./sd start.')
        if detailed:
            from concurrent.futures import ThreadPoolExecutor
            video = '--debug-image' in bridge['Config']['Cmd']
            mode = 'video' if video else 'detections'
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = [pool.submit(self.probe, key, 10, 18)
                           for key in ('rgb', 'onboard', mode)]
                codes = [job.result() for job in results]
            if any(codes):
                raise Failure('Incomplete stream. Compare the three measurements above.')
            return 0
        if self.probe('rgb', timeout=5):
            raise Failure('No healthy camera stream. Check ./sd start.')
        if key == 'stopped':
            print('PAUSED. Use ./sd target laptop to resume.')
            return 0
        video = '--debug-image' in bridge['Config']['Cmd']
        mode = 'video' if video else 'detections'
        if self.probe(mode, duration=2, timeout=7):
            raise Failure('Output stream unavailable. Check ./sd logs.')
        print('READY', self.ns + ('/image_annotated' if video else '/detections (video off)'))
        return 0


def main():
    parser = argparse.ArgumentParser(prog='./sd')
    sub = parser.add_subparsers(dest='action', required=True)
    start = sub.add_parser('start')
    start.add_argument('key', nargs='?', choices=KEYS, default='laptop')
    start.add_argument('--no-video', action='store_true')
    sub.add_parser('target').add_argument('key', choices=KEYS+['stop'])
    for action in ('status', 'check', 'stop', 'logs'):
        sub.add_parser(action)
    args = parser.parse_args()
    stack = Stack()
    lock = open('drone.env', 'r')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise Failure('Another ./sd command is still running.')
    if args.action == 'stop':
        return stack.stop()
    if args.action == 'logs':
        for name in stack.images:
            c = stack.get(name)
            if c:
                out = docker('logs', '--tail', '15', c['Id'])
                print(name, out.stdout, out.stderr)
        return
    if args.action == 'target':
        return stack.select(args.key)
    if args.action == 'start':
        if not XML.is_file() or not Path('probe.py').is_file():
            raise Failure('Missing cyclonedds.xml or probe.py.')
        try:
            stack.start(args.key, not args.no_video)
        except (Exception, KeyboardInterrupt):
            for name, cid in reversed(stack.started):
                try:
                    stack.stop_one(name, cid)
                except Exception as error:
                    print(error, file=sys.stderr)
            raise
    else:
        return stack.status(args.action == 'check')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (Failure, OSError, ValueError, subprocess.TimeoutExpired) as error:
        sys.exit('ERROR: ' + str(error))
