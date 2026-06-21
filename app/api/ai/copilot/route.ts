import type { NextRequest } from 'next/server';

import { generateText } from 'ai';
import { NextResponse } from 'next/server';

import {
  createDeepSeekProvider,
  getDeepSeekApiKey,
  resolveDeepSeekModel,
} from '@/lib/deepseek-ai';

export async function POST(req: NextRequest) {
  const {
    apiKey: key,
    model,
    prompt,
    system,
  } = await req.json();

  const apiKey = getDeepSeekApiKey(key);

  if (!apiKey) {
    return NextResponse.json(
      { error: 'Missing DeepSeek API key.' },
      { status: 401 }
    );
  }

  try {
    const deepSeekProvider = createDeepSeekProvider(apiKey);

    const result = await generateText({
      abortSignal: req.signal,
      maxOutputTokens: 50,
      model: deepSeekProvider(resolveDeepSeekModel(model)),
      prompt,
      system,
      temperature: 0.7,
    });

    return NextResponse.json(result);
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') {
      return NextResponse.json(null, { status: 408 });
    }

    return NextResponse.json(
      { error: 'Failed to process AI request' },
      { status: 500 }
    );
  }
}
