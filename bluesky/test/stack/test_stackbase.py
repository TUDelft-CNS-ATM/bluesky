''' Tests for stack() and the STACK signal. '''
from bluesky.core.signal import Signal
from bluesky.network import context as ctx
from bluesky.stack.stackbase import Stack, stack, on_stack_received


def test_local_stack_emits_signal_and_queues_once():
    Stack.reset()
    seen = []
    observer = lambda *cmds, **kw: seen.append((cmds, kw))
    Signal('STACK').connect(observer)
    try:
        stack('CRE KL204 B744 52 4 0 FL100 250; HDG KL204 90', sender_id=None)
    finally:
        Signal('STACK').disconnect(observer)

    assert seen == [(('CRE KL204 B744 52 4 0 FL100 250; HDG KL204 90',), {'sender_id': None})]
    assert Stack.cmdstack == [('CRE KL204 B744 52 4 0 FL100 250', None), (' HDG KL204 90', None)]


def test_network_stack_takes_sender_from_context():
    Stack.reset()
    ctx.sender_id = b'C1234'
    try:
        # Network messages are emitted without a sender_id keyword
        on_stack_received('PAN EHAM')
    finally:
        ctx.sender_id = None
    assert Stack.cmdstack == [('PAN EHAM', b'C1234')]
