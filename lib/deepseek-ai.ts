import { createOpenAICompatible } from '@ai-sdk/openai-compatible';

export const DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
export const DEEPSEEK_MODEL = 'deepseek-v4-flash';

export const getDeepSeekApiKey = (apiKey?: string) =>
  apiKey || process.env.DEEPSEEK_API_KEY || process.env.AI_GATEWAY_API_KEY;

export const createDeepSeekProvider = (apiKey: string) =>
  createOpenAICompatible({
    apiKey,
    baseURL: process.env.DEEPSEEK_BASE_URL || DEEPSEEK_BASE_URL,
    name: 'deepseek',
  });

export const resolveDeepSeekModel = (model?: string) => {
  if (!model || !model.startsWith('deepseek')) {
    return DEEPSEEK_MODEL;
  }

  return model.replace(/^deepseek\//, '');
};
