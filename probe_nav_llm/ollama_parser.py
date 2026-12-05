"""Local structured instruction parsing for the simulated probe."""
from http.client import HTTPConnection, HTTPException
import json
import re

import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from probe_nav_llm.language_parser_node import LanguageParserNode

DIRECTIONS = {'left': ('y', -1), 'right': ('y', 1), 'up': ('z', 1),
              'down': ('z', -1), 'forward': ('x', 1), 'back': ('x', -1)}
SCALES = {'small': .5, 'normal': 1., 'large': 2.}
PROMPT = """Classify one simulated probe command. Return JSON only.
Supported targets: {regions}. Use abdomen for belly/stomach, heart for cardiac.
Use relative for a movement without a named target. Use reject for unrelated,
negated, ambiguous, unsupported or multiple requests. Never guess a kidney side.
Directions are extra movements only. Left/right in a kidney name is NOT a movement.
Use normal size unless slightly (small) or far (large). Examples:
scan the left kidney => {{"region":"left_kidney","directions":[],"size":"normal"}}
please examine the liver => {{"region":"liver","directions":[],"size":"normal"}}
move slightly left and up => {{"region":"relative","directions":["left","up"],"size":"small"}}
return home => {{"region":"home","directions":[],"size":"normal"}}
scan the brain => {{"region":"reject","directions":[],"size":"normal"}}
"""


def query(text, model, regions):
    fields = {
        'region': {'type': 'string', 'enum': [*regions, 'relative', 'reject']},
        'directions': {'type': 'array', 'items': {'type': 'string', 'enum': list(DIRECTIONS)},
                       'maxItems': 3},
        'size': {'type': 'string', 'enum': list(SCALES)},
    }
    payload = {'model': model, 'stream': False, 'options': {'temperature': 0, 'num_predict': 96},
               'format': {'type': 'object', 'properties': fields, 'required': list(fields),
                          'additionalProperties': False},
               'messages': [{'role': 'system', 'content': PROMPT.format(regions=', '.join(regions))},
                            {'role': 'user', 'content': text}]}
    conn = HTTPConnection('127.0.0.1', 11434, timeout=40)
    try:
        conn.request('POST', '/api/chat', json.dumps(payload), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f'Ollama HTTP {response.status}. Check ollama list and model {model}')
        result = json.load(response)
        if not result['done'] or result.get('done_reason') == 'length':
            raise ValueError('Incomplete model response')
        return json.loads(result['message']['content'])
    finally:
        conn.close()


ALIASES = {
    'abdomen': ('abdominal', 'belly', 'stomach'),
    'heart': ('cardiac',), 'liver': ('hepatic',), 'bladder': ('urinary bladder',),
    'left_kidney': ('left renal',), 'right_kidney': ('right renal',),
    'home': ('center', 'centre', 'start', 'starting position', 'initial position'),
}


def check_evidence(text, region, regions):
    """Veto unsupported model guesses without selecting a replacement target."""
    words = ' '.join(re.findall(r"[a-z']+", text.lower()))
    if re.search(r"\b(no|not|never|avoid|don't|dont|stop|cancel|except|without)\b", words):
        raise ValueError('Negated or canceled command')
    mentioned = {key for key in regions
                 if any(re.search(r'\b' + re.escape(term) + r'\b', words)
                        for term in (key.replace('_', ' '), *ALIASES.get(key, ())))}
    if region == 'relative':
        if not mentioned and re.search(r'\b(left|right|up|down|forward|back|backward|higher|lower)\b', words):
            return
    elif mentioned == {region}:
        return
    raise ValueError('Please specify one supported scan region or movement')


def resolve(intent, regions, previous, step):
    if not isinstance(intent, dict) or set(intent) != {'region', 'directions', 'size'}:
        raise ValueError('Invalid command format')
    region, directions, size = intent['region'], intent['directions'], intent['size']
    if region == 'reject' or (region != 'relative' and region not in regions):
        raise ValueError('Please specify one supported scan region or movement')
    if not isinstance(directions, list) or size not in SCALES or (region == 'relative' and not directions):
        raise ValueError('Invalid movement')
    target = dict(previous if region == 'relative' else regions[region])
    axes = set()
    for direction in directions:
        if direction not in DIRECTIONS:
            raise ValueError('Unknown direction')
        axis, sign = DIRECTIONS[direction]
        if axis in axes:
            raise ValueError('Conflicting movement directions')
        axes.add(axis)
        target[axis] += sign * step * SCALES[size]
    return target


class OllamaParser(LanguageParserNode):
    def __init__(self):
        super().__init__('ollama_parser')
        self.model = self.declare_parameter('model', 'qwen2.5:1.5b').value
        self.previous = self.regions['home']
        self.get_logger().info(f'Local Ollama parser ready ({self.model})')

    def on_command(self, msg):
        try:
            text = msg.data.strip()
            if not text or len(text) > 512:
                raise ValueError('Expected 1–512 characters')
            intent = query(text, self.model, self.regions)
            target = resolve(intent, self.regions, self.previous, self.step)
            check_evidence(text, intent['region'], self.regions)
            if self.robot_base_targets and not (abs(target['y']) <= .17 and -.10 <= target['z'] <= .42):
                raise ValueError('Target outside phantom scan area')
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            feedback = f'Ollama parse failed: {error}'
            self.get_logger().warning(feedback)
        else:
            self.publish_target(target)
            self.previous = target
            feedback = f"Ollama: {intent['region']} {intent['directions']} -> {target}"
            self.get_logger().info(feedback)
        self.pub_feedback.publish(String(data=feedback))


def main(args=None):
    rclpy.init(args=args)
    node = OllamaParser()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
