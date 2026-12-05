from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from std_msgs.msg import String

from probe_nav_llm import ollama_parser as parser

REGIONS = {'home': dict(x=0., y=0., z=.15), 'left_kidney': dict(x=.2, y=-.11, z=.19)}


def test_named_and_relative_commands():
    target = parser.resolve(dict(region='left_kidney', directions=[], size='normal'),
                            REGIONS, REGIONS['home'], .02)
    assert target == REGIONS['left_kidney']
    shifted = parser.resolve(dict(region='relative', directions=['up', 'left'], size='small'),
                             REGIONS, target, .02)
    assert shifted == pytest.approx(dict(x=.2, y=-.12, z=.20))
    assert target == REGIONS['left_kidney']


@pytest.mark.parametrize('reply', [
    {}, None, dict(region='unknown', directions=[], size='normal'),
    dict(region='reject', directions=[], size='normal'),
    dict(region='relative', directions=[], size='normal'),
    dict(region='home', directions=['left', 'right'], size='normal'),
    dict(region='home', directions=['left'], size='unbounded'),
    dict(region='home', directions=[], size='small', x=123),
    ConnectionRefusedError('offline'),
])
def test_failure_does_not_publish(monkeypatch, reply):
    node = SimpleNamespace(model='test', regions=REGIONS, previous=REGIONS['home'],
                           step=.02, robot_base_targets=True, publish_target=Mock(),
                           pub_feedback=Mock(), get_logger=Mock())
    monkeypatch.setattr(parser, 'query', Mock(side_effect=[reply]))
    parser.OllamaParser.on_command(node, String(data='test command'))
    node.publish_target.assert_not_called()
    assert node.pub_feedback.publish.call_args.args[0].data.startswith('Ollama parse failed')


@pytest.mark.parametrize('text', ['scan the brain', 'scan the right kidney',
                                  'do not scan the left kidney', 'scan the left kidney and heart'])
def test_wrong_model_guess_is_vetoed(text):
    with pytest.raises(ValueError):
        parser.check_evidence(text, 'left_kidney', ['heart', 'left_kidney', 'right_kidney'])


def test_supported_evidence():
    parser.check_evidence('scan the left kidney', 'left_kidney', REGIONS)
    parser.check_evidence('move slightly left', 'relative', REGIONS)
