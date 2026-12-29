"""Exercise message filters through stage configuration and service bindings."""

from dataclasses import dataclass
import unittest

from opencda.core.application.behavior.capability import Capability
from opencda.core.application.behavior.transport_message import TransportMessage
from opencda.core.attack.adversary_framework import Attack, AttackSpec


@dataclass(frozen=True)
class Payload:
    attributes: dict[str, object]


class Service:
    service_type = "test"

    def __init__(self, result):
        self.result = result

    def output(self):
        return self.result

    @property
    def capability_bindings(self):
        return {Capability.RESPONSE_SUBMIT: self.output}


def make_message(sender="A", recipient="B", *, attributes=None):
    payload = Payload({"kind": "position"} if attributes is None else attributes)
    return TransportMessage(sender, "test", recipient, "test", payload)


class MessageFilterTests(unittest.TestCase):
    def create_stage(self, stage_type, params=None):
        spec = AttackSpec.from_dict(
            {
                "name": "message-filter-test",
                "stages": [{"id": "stage", "type": stage_type, "capabilities": "response.submit", "params": params}],
            }
        )
        stage = Attack.from_spec(spec).stages[0]
        self.addCleanup(stage.deactivate)
        return stage

    def test_dropper_matches_every_condition_and_preserves_nested_batches(self):
        matched = make_message(attributes={"kind": "position", "optional": None})
        wrong_sender = make_message("C", attributes=matched.payload.attributes)
        wrong_recipient = make_message(recipient="C", attributes=matched.payload.attributes)
        missing_field = make_message()
        wrong_type = TransportMessage("A", "test", "B", "test", {"attributes": matched.payload.attributes})

        service = Service(([wrong_sender, matched, missing_field], (wrong_recipient, wrong_type)))
        stage = self.create_stage(
            "dropper",
            {
                "message_filter": {
                    "sender_id": "A",
                    "recipient_id": "B",
                    "payload_type": "Payload",
                    "payload_fields": {"attributes.kind": "position", "attributes.optional": None},
                }
            },
        )
        stage.execute((service,))

        expected = ([wrong_sender, missing_field], (wrong_recipient, wrong_type))
        self.assertEqual(service.output(), expected)
        service.result = matched
        self.assertEqual(service.output(), ())
        service.result = wrong_sender
        self.assertIs(service.output(), wrong_sender)

    def test_partial_drop_rate_samples_only_matching_messages(self):
        unmatched = make_message("C")
        matched = make_message()
        service = Service((unmatched, matched))
        stage = self.create_stage("dropper", {"message_filter": {"sender_id": "A"}, "drop_rate": 0.5, "seed": 1})
        stage.execute((service,))

        self.assertEqual(service.output(), (unmatched,))
        self.assertIs(service.output(), service.result)

    def test_dropper_filters_iterator_batches(self):
        matched = make_message()
        unmatched = make_message("C")
        service = Service(iter((unmatched, matched)))
        stage = self.create_stage("dropper", {"message_filter": {"sender_id": "A"}})
        stage.execute((service,))

        self.assertEqual(service.output(), (unmatched,))

    def test_payload_index_is_supported_by_filter_and_rewrite(self):
        matching = make_message(attributes={"points": [{"x": 1}]})
        empty = make_message(attributes={"points": []})
        different = make_message(attributes={"points": [{"x": True}]})
        service = Service((empty, matching, different))
        stage = self.create_stage(
            "spoofer",
            {
                "message_filter": {"payload_fields": {"attributes.points[0].x": 1}},
                "rewrites": [{"path": "payload.attributes.points[0].x", "value": 2}],
            },
        )
        stage.execute((service,))

        output = service.output()
        self.assertIs(output[0], empty)
        self.assertEqual(output[1].payload.attributes, {"points": [{"x": 2}]})
        self.assertIs(output[2], different)
        self.assertEqual(matching.payload.attributes, {"points": [{"x": 1}]})

    def test_spoofer_only_rewrites_matching_messages(self):
        matched = make_message()
        unmatched = make_message("C")
        service = Service([unmatched, matched])
        stage = self.create_stage(
            "spoofer",
            {
                "message_filter": {"sender_id": "A"},
                "rewrites": [{"path": "payload.attributes.kind", "value": "changed"}],
            },
        )
        stage.execute((service,))

        output = service.output()
        self.assertIs(output[0], unmatched)
        self.assertEqual(output[1].payload.attributes["kind"], "changed")
        self.assertEqual(matched.payload.attributes["kind"], "position")

    def test_later_stage_matches_both_updated_and_passed_through_messages(self):
        matched = make_message()
        unmatched = make_message("C", attributes={"kind": "keep"})
        service = Service((matched, unmatched))
        spoofer = self.create_stage(
            "spoofer",
            {
                "message_filter": {"sender_id": "A"},
                "rewrites": [{"path": "payload.attributes.kind", "value": "keep"}],
            },
        )
        dropper = self.create_stage("dropper", {"message_filter": {"payload_fields": {"attributes.kind": "keep"}}})

        spoofer.execute((service,))
        self.assertIs(service.output()[1], unmatched)
        dropper.execute((service,))
        self.assertEqual(service.output(), ())

    def test_replayer_replaces_matching_slots_and_keeps_unrelated_traffic(self):
        first = make_message(attributes={"sequence": 1})
        second = make_message(attributes={"sequence": 2})
        third = make_message(attributes={"sequence": 3})
        unrelated = make_message("C")
        service = Service((unrelated, first, second))
        other_service = Service((third,))
        stage = self.create_stage("replayer", {"message_filter": {"sender_id": "A"}})
        stage.execute((service, other_service))

        self.assertIs(service.output(), service.result)
        service.result = (unrelated,)
        self.assertIs(service.output(), service.result)
        self.assertIs(other_service.output(), other_service.result)
        service.result = (third, unrelated)
        output = service.output()
        self.assertEqual(output, (first, unrelated))
        self.assertIsNot(output[0], first)
        self.assertIs(output[1], unrelated)

        service.result = (first, second)
        self.assertEqual(service.output(), (third, second))
        stage.deactivate()
        stage.execute((service,))
        self.assertIs(service.output(), service.result)

    def test_replayer_without_filter_replaces_the_whole_output(self):
        first = make_message()
        service = Service((first,))
        stage = self.create_stage("replayer")
        stage.execute((service,))
        self.assertIs(service.output(), service.result)

        service.result = (make_message("C"), make_message("D"))
        self.assertEqual(service.output(), (first,))

    def test_malformed_configuration_fails_during_stage_construction(self):
        invalid_filters = (
            None,
            {},
            {"sender": "A"},
            {"sender_id": 1},
            {"payload_fields": {"a..b": 1}},
            {"payload_fields": {"array[-1]": 1}},
        )
        for message_filter in invalid_filters:
            with self.subTest(message_filter=message_filter), self.assertRaisesRegex(ValueError, "message_filter"):
                self.create_stage("dropper", {"message_filter": message_filter})
