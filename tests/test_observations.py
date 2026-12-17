import pytest

from llmopt.runtime.observations import UnsupportedObservation, capture_call, encode


@pytest.mark.parametrize("value", [None, True, 42, "text", b"bytes", 1.5, float("inf"), float("-inf"), float("nan")])
def test_primitive_encodings_are_stable(value):
    assert encode(value) == encode(value)


def test_types_and_order_are_preserved():
    assert encode(True) != encode(1)
    assert encode([1, 2]) != encode((1, 2))
    assert encode({"a": 1, "b": 2}) != encode({"b": 2, "a": 1})
    assert encode(0.0) != encode(-0.0)
    assert encode({1, 2, 3}) == encode({3, 2, 1})


def test_mutation_stdout_and_result():
    def function(values):
        print("called")
        values.append(3)
        return len(values)

    observation = capture_call(function, ([1, 2],))
    assert observation["result"] == encode(3)
    assert observation["stdout"] == "called\n"
    assert observation["args_after"] == encode(([1, 2, 3],))


def test_exception_type_and_message():
    def fail():
        raise ValueError("expected")

    value = capture_call(fail)
    assert value["exception"] == {"type": "builtins.ValueError", "message": "expected"}
    assert value["result"] == encode(None)


def test_cycles_and_custom_objects_require_an_adapter():
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(UnsupportedObservation, match="Cyclic"):
        encode(cyclic)
    with pytest.raises(UnsupportedObservation):
        encode(object())


def test_shared_but_acyclic_reference_is_supported():
    shared = [1]
    assert encode([shared, shared]) == encode([[1], [1]])


def test_generator_not_silently_consumed():
    with pytest.raises(UnsupportedObservation):
        encode(iter([1, 2]))


def test_returning_the_argument_itself_differs_from_returning_an_equal_copy():
    def in_place(values):
        values.sort()
        return values

    def copy_back(values):
        result = sorted(values)
        values[:] = result
        return result

    original, candidate = capture_call(in_place, ([3, 1, 2],)), capture_call(copy_back, ([3, 1, 2],))
    assert original["result"] == candidate["result"] and original["args_after"] == candidate["args_after"]
    assert original["result_is_argument"] == [0] and candidate["result_is_argument"] == []


def test_immutable_results_carry_no_identity():
    assert "result_is_argument" not in capture_call(lambda value: value, (10**30,))
