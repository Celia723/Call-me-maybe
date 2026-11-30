*This project has been created as part of the 42 curriculum by
ceboyero*

# Call Me Maybe

## Description

Call Me Maybe is a function-calling system that translates natural
language prompts into structured JSON function calls using a Large
Language Model (LLM).

Instead of directly answering a user's question, the system identifies
the function that should be called and extracts the corresponding
parameters.

For example, given the prompt:

`What is the sum of 2 and 3?`

The system should generate a function call containing the function name
and its arguments, rather than returning the result of the calculation.

The project uses the `Qwen/Qwen3-0.6B` language model and implements
constrained decoding to guide token generation towards a valid JSON
structure.

## Features

-   Natural language prompt processing.
-   Function selection using an LLM.
-   Parameter extraction according to function definitions.
-   Token-by-token constrained decoding.
-   JSON validation using Pydantic.
-   Configurable input, function definition and output paths.
-   Automatic creation of the output directory.
-   Error handling for invalid or missing input files.

## Project Structure

``` text
.
├── data/
│   ├── input/
│   │   ├── function_calling_tests.json
│   │   └── functions_definition.json
│   └── output/                 # Generated at runtime
├── llm_sdk/
├── src/
│   ├── __main__.py
│   ├── parser.py
│   ├── prompt_builder.py
│   ├── llm.py
│   ├── validator.py
│   └── output_file.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Instructions

### Requirements

-   Python 3.10 or later.
-   `uv` package manager.
-   The provided `llm_sdk` package.

### Installation

Synchronize the project dependencies:

``` bash
uv sync
```

### Execution

Run the project with its default configuration:

``` bash
uv run python -m src
```

You can also provide custom paths:

``` bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

The program reads the prompts and function definitions, processes each
prompt and generates the corresponding function call.

The output directory is created automatically if it does not exist.

## Input Files

The program uses two JSON input files.

### 1. function_calling_tests.json

Contains an array of natural language prompts.

Example:

``` json
[
    {
        "prompt": "What is the sum of 2 and 3?"
    },
    {
        "prompt": "Reverse the string 'hello'"
    }
]
```

### 2. functions_definition.json

Contains the available function definitions. Each definition includes:

-   `name`: function name.
-   `description`: explanation of what the function does.
-   `parameters`: parameter names and their types.
-   `returns`: return type.

These definitions are included in the prompt sent to the LLM and are
also used by the Validator to identify the expected parameter types.

## Algorithm and Generation Pipeline

The implementation is divided into several stages.

### 1. Input parsing

The `Parser` class handles command-line arguments and reads the input
files.

It uses Pydantic's `TypeAdapter` to validate the input JSON against the
expected models, creating validated `Prompt` and `FunctionDefinition`
objects.

It also provides compact JSON representations of the function
definitions, which are used when building the model prompt.

### 2. Prompt construction

For each input prompt, `PromptBuilder` combines:

-   The original natural language request.
-   The available function definitions.
-   The instructions and formatting template.

This produces the complete text that will be sent to the model.

### 3. Tokenization and LLM interaction

The `LLM` class wraps the provided `Small_LLM_Model` from `llm_sdk`.

The complete prompt is encoded into token IDs. The model processes these
IDs and returns logits, which represent scores for the possible next
tokens.

The implementation selects the highest-scoring token among those allowed
by the Validator.

### 4. Constrained decoding

The `Validator` guides generation by restricting which tokens can be
selected at each step.

It maintains the generated text and tracks the current generation
context.

The vocabulary is initialized by decoding individual token IDs and
grouping tokens into categories:

-   Structural tokens: characters used for JSON structure.
-   Number tokens: characters used in numeric values.
-   Boolean tokens: characters used in boolean values.
-   All tokens: unrestricted tokens, used while generating string
    content.

At each generation step:

1.  The model produces logits for the next token.
2.  The Validator analyses the current generated text.
3.  It determines which token category is allowed in the current
    context.
4.  The LLM selects the highest-scoring token from the allowed tokens.
5.  The selected token is added to the generated sequence.
6.  The Validator updates its context.

This process repeats until the generated text can be parsed as a JSON
dictionary.

The implementation uses context-based token filtering to guide the
generation process rather than relying only on instructions in the
prompt.

### 5. Output validation

After generation finishes, the token IDs are decoded into text.

The generated JSON is then validated using Pydantic against the
`FunctionGenerated` model.

Only validated results are appended to the output collection.

### 6. Output generation

Once all prompts have been processed, `OutputFile` combines each
original prompt with its generated function name and parameters.

The final list is serialized as JSON and written to the configured
output path.

## Design Decisions

### Separation of responsibilities

The implementation uses separate classes for different tasks:

-   `Parser`: command-line arguments and input validation.
-   `PromptBuilder`: construction of the complete model prompt.
-   `LLM`: interaction with the language model and token generation.
-   `Validator`: context tracking and token restrictions.
-   `OutputFile`: collection and serialization of the results.

This separation makes the different stages easier to understand and
maintain.

### Greedy token selection

At each generation step, the implementation chooses the token with the
highest logit among the allowed tokens.

This approach is deterministic for the same model output and
allowed-token set.

### Pydantic validation

Pydantic is used to validate both input data and generated function-call
data, ensuring that the resulting objects follow the expected models.

## Performance and Reliability

The project uses the Qwen3-0.6B model, a relatively small language
model.

Constrained decoding helps improve the structural reliability of the
generated JSON by restricting token choices during generation.

The implementation also performs a final Pydantic validation before
storing each generated result.

The following aspects should be evaluated through testing:

-   Function selection accuracy.
-   Parameter extraction accuracy.
-   JSON parsing and schema validation.
-   Execution time for multiple prompts.
-   Behaviour with ambiguous prompts and edge cases.

No numerical accuracy or execution-time benchmark is claimed here
without measured test results.

## Challenges Faced

Some of the main challenges in this project include:

-   Understanding how an LLM generates text token by token.
-   Working with token IDs, logits and the model tokenizer.
-   Restricting token generation without relying exclusively on prompt
    instructions.
-   Tracking the current JSON generation context.
-   Identifying the current function and parameter type.
-   Handling invalid input data and validating generated JSON.

The constrained decoding implementation addresses these challenges by
combining model logits with context-dependent token restrictions.

## Testing Strategy

The implementation can be tested using different input prompts and
function definitions.

The testing process should include:

-   Valid and invalid input JSON files.
-   Missing input files.
-   Empty prompts and function definitions.
-   Different function names and parameter types.
-   Numeric, string and boolean parameters.
-   Prompts requiring different functions.
-   Multiple prompts in a single input file.
-   Ambiguous requests and functions with multiple parameters.

The output should be checked to ensure that it is valid JSON and
contains the required `prompt`, `name` and `parameters` fields.

## Example Usage

Run the project:

``` bash
uv run python -m src
```

Example input:

``` json
[
    {
        "prompt": "What is the sum of 2 and 3?"
    }
]
```

Example function definition:

``` json
[
    {
        "name": "fn_add_numbers",
        "description": "Add two numbers together.",
        "parameters": {
            "a": {
                "type": "number"
            },
            "b": {
                "type": "number"
            }
        },
        "returns": {
            "type": "number"
        }
    }
]
```

Example output:

``` json
[
    {
        "prompt": "What is the sum of 2 and 3?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 2.0,
            "b": 3.0
        }
    }
]
```

## Resources

-   [42 Project Subject -- Call Me Maybe](https://42.fr/)
-   [Python Documentation](https://docs.python.org/3/)
-   [Pydantic Documentation](https://docs.pydantic.dev/)
-   [NumPy Documentation](https://numpy.org/doc/)
-   [Qwen3 Model -- Hugging
    Face](https://huggingface.co/Qwen/Qwen3-0.6B)
-   [JSON Documentation](https://docs.python.org/3/library/json.html)

### Use of AI

AI tools were used as learning and support resources during the project.

They helped with understanding technical concepts such as LLMs,
tokenization, logits, constrained decoding, JSON validation and the
interaction between the different project components.

AI was also used to help review explanations, clarify implementation
details and prepare project documentation. Generated explanations and
suggestions were reviewed against the project implementation and
subject.
