defmodule Sagents.ToolsForStateTest do
  use Sagents.BaseCase, async: true
  use Mimic

  alias Sagents.{Agent, State}
  alias LangChain.ChatModels.ChatAnthropic
  alias LangChain.Message
  alias LangChain.Message.ToolCall
  alias LangChain.Function
  alias Sagents.Middleware

  setup :verify_on_exit!

  defp errors_on(changeset) do
    Ecto.Changeset.traverse_errors(changeset, fn {msg, opts} ->
      Regex.replace(~r"%{(\w+)}", msg, fn _, key ->
        opts |> Keyword.get(String.to_existing_atom(key), key) |> to_string()
      end)
    end)
  end

  defp tool(name) do
    Function.new!(%{
      name: name,
      description: "#{name} tool",
      parameters_schema: %{type: "object", properties: %{}},
      function: fn _args, context ->
        send(self(), {:tool_context, name, context})
        {:ok, "#{name} ok"}
      end
    })
  end

  defmodule DuplicateNameMiddleware do
    @behaviour Middleware

    @impl true
    def init(opts), do: {:ok, Map.new(opts)}

    @impl true
    def system_prompt(_config), do: ""

    @impl true
    def tools(_config) do
      [
        Function.new!(%{
          name: "shared_tool",
          description: "From middleware",
          function: fn _args, _ctx -> {:ok, "mw"} end
        })
      ]
    end
  end

  defmodule MarkReadyMiddleware do
    @behaviour Middleware

    @impl true
    def init(opts), do: {:ok, Map.new(opts)}

    @impl true
    def system_prompt(_config), do: ""

    @impl true
    def tools(_config), do: []

    @impl true
    def before_model(state, _config) do
      {:ok, %{state | metadata: Map.put(state.metadata || %{}, :ready?, true)}}
    end
  end

  describe "default tools_for_state" do
    test "returns full agent.tools with selection.source == :static" do
      a = tool("a")
      b = tool("b")

      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [a, b], middleware: []},
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})

      assert {:ok, %{tools: resolved, selection: %{source: :static}}} =
               Agent.tools_for_state(agent, state)

      assert Enum.map(resolved, & &1.name) == ["a", "b"]
    end

    test "parent_tools equals add_tools list on the built chain" do
      a = tool("a")
      b = tool("b")

      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [a, b], middleware: []},
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})
      {:ok, chain} = Agent.build_chain(agent, state.messages, state, [])

      assert Enum.map(chain.tools, & &1.name) == ["a", "b"]
      assert Enum.map(chain.custom_context.parent_tools, & &1.name) == ["a", "b"]
      assert chain.custom_context.parent_tools == chain.tools
      assert chain.custom_context.tool_selection == %{source: :static}
    end
  end

  describe "custom tools_for_state selector" do
    test "filters tools after before_model and before chain serialization" do
      test_pid = self()

      a = tool("a")
      b = tool("b")
      c = tool("c")

      selector = fn agent, state ->
        send(test_pid, {:selector_called, state.metadata[:ready?]})
        selected = Enum.filter(agent.tools, &(&1.name in ["a", "c"]))

        {:ok,
         %{
           tools: selected,
           selection: %{source: :request, promoted_names: ["a", "c"]}
         }}
      end

      {:ok, agent} =
        Agent.new(
          %{
            model: mock_model(),
            tools: [a, b, c],
            middleware: [MarkReadyMiddleware],
            tools_for_state: selector
          },
          replace_default_middleware: true
        )

      ChatAnthropic
      |> expect(:call, fn _model, _messages, tools ->
        send(test_pid, {:llm_tools, Enum.map(tools, & &1.name)})
        {:ok, [Message.new_assistant!("done")]}
      end)

      state = State.new!(%{messages: [Message.new_user!("hi")], metadata: %{}})
      assert {:ok, _final} = Agent.execute(agent, state)

      assert_received {:selector_called, true}
      assert_received {:llm_tools, names}
      assert names == ["a", "c"]
    end

    test "parent_tools matches filtered add_tools list" do
      a = tool("keep")
      b = tool("drop")

      selector = fn agent, _state ->
        {:ok,
         %{
           tools: Enum.filter(agent.tools, &(&1.name == "keep")),
           selection: %{source: :filtered}
         }}
      end

      {:ok, agent} =
        Agent.new(
          %{
            model: mock_model(),
            tools: [a, b],
            middleware: [],
            tools_for_state: selector
          },
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})
      {:ok, chain} = Agent.build_chain(agent, state.messages, state, [])

      assert Enum.map(chain.tools, & &1.name) == ["keep"]
      assert Enum.map(chain.custom_context.parent_tools, & &1.name) == ["keep"]
      assert chain.custom_context.parent_tools == chain.tools
      assert chain.custom_context.tool_selection == %{source: :filtered}
    end

    test "selector error propagates from execute" do
      {:ok, agent} =
        Agent.new(
          %{
            model: mock_model(),
            tools: [tool("a")],
            middleware: [],
            tools_for_state: fn _agent, _state -> {:error, :budget_exceeded} end
          },
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})
      assert {:error, :budget_exceeded} = Agent.execute(agent, state)
    end
  end

  describe "duplicate tool name rejection" do
    test "Agent.new rejects duplicate names with source provenance" do
      shared =
        Function.new!(%{
          name: "shared_tool",
          description: "From agent tools",
          function: fn _args, _ctx -> {:ok, "agent"} end
        })

      assert {:error, changeset} =
               Agent.new(
                 %{
                   model: mock_model(),
                   tools: [shared],
                   middleware: [DuplicateNameMiddleware]
                 },
                 replace_default_middleware: true
               )

      assert %{tools: [msg]} = errors_on(changeset)
      assert msg =~ "duplicate tool name"
      assert msg =~ "shared_tool"
      assert msg =~ "agent_tools"
      assert msg =~ "middleware"
    end

    test "tools_for_state rejects duplicate names in resolved list" do
      dup_a =
        Function.new!(%{
          name: "dup",
          description: "first",
          function: fn _, _ -> {:ok, "a"} end
        })

      dup_b =
        Function.new!(%{
          name: "dup",
          description: "second",
          function: fn _, _ -> {:ok, "b"} end
        })

      {:ok, agent} =
        Agent.new(
          %{
            model: mock_model(),
            tools: [tool("ok")],
            middleware: [],
            tools_for_state: fn _agent, _state ->
              {:ok, %{tools: [dup_a, dup_b], selection: %{source: :bad}}}
            end
          },
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})

      assert {:error,
              %{
                type: :duplicate_tool_name,
                name: "dup",
                sources: [_first, _second]
              }} = Agent.build_chain(agent, state.messages, state, [])
    end
  end

  describe "yield_on_tool_success option validation" do
    test "rejects empty list" do
      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [tool("a")], middleware: []},
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})

      assert {:error, msg} =
               Agent.execute(agent, state, yield_on_tool_success: [])

      assert msg =~ "yield_on_tool_success"
      assert msg =~ "non-empty"
    end

    test "is mutually exclusive with until_tool_success" do
      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [tool("a")], middleware: []},
          replace_default_middleware: true
        )

      state = State.new!(%{messages: [Message.new_user!("hi")]})

      assert {:error, msg} =
               Agent.execute(agent, state,
                 until_tool_success: "a",
                 yield_on_tool_success: ["a"]
               )

      assert msg =~ "mutually exclusive"
    end

    test "yields tool result when target succeeds during execute" do
      load_tools =
        Function.new!(%{
          name: "load_tools",
          description: "discovery",
          parameters_schema: %{type: "object", properties: %{}},
          function: fn _args, _ctx -> {:ok, "loaded", ["x"]} end
        })

      visual =
        Function.new!(%{
          name: "visual",
          description: "router",
          parameters_schema: %{type: "object", properties: %{}},
          function: fn _args, _ctx -> {:ok, "promoted", ["diagram"]} end
        })

      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [load_tools, visual], middleware: []},
          replace_default_middleware: true
        )

      ChatAnthropic
      |> expect(:call, fn _model, _messages, _tools ->
        {:ok,
         [
           Message.new_assistant!(%{
             tool_calls: [
               ToolCall.new!(%{
                 call_id: "c1",
                 name: "visual",
                 arguments: %{}
               })
             ]
           })
         ]}
      end)

      state = State.new!(%{messages: [Message.new_user!("show visuals")]})

      assert {:ok, _state, %LangChain.Message.ToolResult{name: "visual", is_error: false}} =
               Agent.execute(agent, state, yield_on_tool_success: ["load_tools", "visual"])
    end

    test "completes normally when yield target is unused" do
      {:ok, agent} =
        Agent.new(
          %{model: mock_model(), tools: [tool("visual")], middleware: []},
          replace_default_middleware: true
        )

      ChatAnthropic
      |> expect(:call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!("plain answer")]}
      end)

      state = State.new!(%{messages: [Message.new_user!("hello")]})

      assert {:ok, %State{}} =
               Agent.execute(agent, state, yield_on_tool_success: ["visual"])
    end
  end

  describe "tool invocation with filtered parent_tools" do
    test "invoked tool receives parent_tools equal to chain tools" do
      test_pid = self()

      keep =
        Function.new!(%{
          name: "keep",
          description: "kept",
          parameters_schema: %{type: "object", properties: %{}},
          function: fn _args, context ->
            send(test_pid, {:ctx, context})
            {:ok, "ok"}
          end
        })

      drop = tool("drop")

      selector = fn agent, _state ->
        {:ok,
         %{
           tools: Enum.filter(agent.tools, &(&1.name == "keep")),
           selection: %{source: :filtered}
         }}
      end

      {:ok, agent} =
        Agent.new(
          %{
            model: mock_model(),
            tools: [keep, drop],
            middleware: [],
            tools_for_state: selector
          },
          replace_default_middleware: true
        )

      ChatAnthropic
      |> expect(:call, fn _model, _messages, _tools ->
        {:ok,
         [
           Message.new_assistant!(%{
             tool_calls: [
               ToolCall.new!(%{
                 call_id: "c1",
                 name: "keep",
                 arguments: %{}
               })
             ]
           })
         ]}
      end)
      |> expect(:call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!("done")]}
      end)

      state = State.new!(%{messages: [Message.new_user!("use keep")]})
      assert {:ok, _} = Agent.execute(agent, state)

      assert_received {:ctx, ctx}
      assert Enum.map(ctx.parent_tools, & &1.name) == ["keep"]
      assert ctx.tool_selection == %{source: :filtered}
    end
  end
end
