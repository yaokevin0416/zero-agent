from __future__ import annotations

import pytest

from zero_agent.llm.types import ToolDefinition
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.registry import ToolRegistry


class TestCalculatorTool:
    @pytest.fixture
    def calc(self) -> CalculatorTool:
        return CalculatorTool()

    @pytest.mark.asyncio
    async def test_simple_addition(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="2 + 3")
        assert result == "5"

    @pytest.mark.asyncio
    async def test_multiplication(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="123 * 456")
        assert result == "56088"

    @pytest.mark.asyncio
    async def test_complex_expression(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="(2 + 3) * 4")
        assert result == "20"

    @pytest.mark.asyncio
    async def test_power(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="2 ** 10")
        assert result == "1024"

    @pytest.mark.asyncio
    async def test_rejects_dangerous_input(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="__import__('os').system('echo pwned')")
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_rejects_invalid_chars(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="print('hello')")
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_negative_numbers(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="-5 + 10")
        assert result == "5"

    @pytest.mark.asyncio
    async def test_float_division(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="7 / 2")
        # Result could be "3.5" or "3.50..." depending on float repr
        assert float(result) == 3.5

    @pytest.mark.asyncio
    async def test_division_by_zero(self, calc: CalculatorTool) -> None:
        result = await calc.execute(expression="1 / 0")
        assert "Error" in result

    def test_to_definition(self, calc: CalculatorTool) -> None:
        defn = calc.to_definition()
        assert defn["type"] == "function"
        assert defn["function"]["name"] == "calculator"


class TestToolRegistry:
    @pytest.fixture
    def registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(CalculatorTool())
        return reg

    def test_register_and_get(self, registry: ToolRegistry) -> None:
        tool = registry.get("calculator")
        assert tool.name == "calculator"

    def test_get_missing_raises(self, registry: ToolRegistry) -> None:
        with pytest.raises(KeyError):
            registry.get("nonexistent")

    def test_contains(self, registry: ToolRegistry) -> None:
        assert "calculator" in registry
        assert "nonexistent" not in registry

    def test_get_definitions(self, registry: ToolRegistry) -> None:
        defs = registry.get_definitions()
        assert len(defs) == 1
        assert isinstance(defs[0], ToolDefinition)
        assert defs[0].name == "calculator"

    @pytest.mark.asyncio
    async def test_execute(self, registry: ToolRegistry) -> None:
        result = await registry.execute("calculator", expression="1 + 1")
        assert result == "2"

    def test_len(self, registry: ToolRegistry) -> None:
        assert len(registry) == 1