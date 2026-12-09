# OpenLux

[OpenLux](https://www.openlux.ai) is an OpenAI-compatible API gateway. One API key reaches chat models from OpenAI, Anthropic, Google, DeepSeek, Alibaba (Qwen), xAI, Moonshot (Kimi), Zhipu (GLM), MiniMax, ByteDance Seed, Xiaomi, Tencent and Meta. This plugin adds OpenLux as a model provider in Dify.

## Setup

1. Create an OpenLux account and an API key at https://www.openlux.ai/register?channel=c_zjr3unxd.
2. In Dify, open **Settings > Model Provider**, find **OpenLux** and click **Setup**.
3. Paste the API key and save. Dify checks the key with a short request to `claude-haiku-5-5`.

## Usage

The plugin lists 68 chat models. Pick one in any Chatflow, Workflow, Agent or Chatbot app. Models that support it accept tool calling, image input, a JSON Schema response format and a reasoning effort setting, and each model shows only the parameters it supports.

To use an OpenLux model that is not in the list, choose **Add Model**, enter its model ID from https://www.openlux.ai/console/models and fill in its context size.

## Requirements

- An OpenLux API key. Usage is billed pay-as-you-go in USD by OpenLux. Model prices are listed at https://www.openlux.ai/console/models?view=table (sign-in required).
- Outbound HTTPS access from the Dify plugin daemon to `api.openlux.ai`.

## Links

- Documentation: https://doc.openlux.ai/en/tutorials/00-intro
- Source code: https://github.com/Cognis-AI-Pte-Ltd/openlux-dify-plugin
- Privacy: see [PRIVACY.md](PRIVACY.md) and https://www.openlux.ai/policies/privacy
- Support: support@cognisai.org
