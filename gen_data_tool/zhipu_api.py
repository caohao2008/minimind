from openai import OpenAI


def glm_generate(prompt, api_key, model="glm-4-flash", max_tokens=256, temperature=0.85):
    if not api_key or not api_key.strip():
        return "[错误] 未配置智谱 API Key，请在侧边栏填写"

    try:
        client = OpenAI(
            api_key=api_key.strip(),
            base_url="https://open.bigmodel.cn/api/paas/v4/"
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not response.choices or response.choices[0].message is None:
            return "[错误] 智谱 API 返回空响应"
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[错误] 智谱 API 调用失败: {e}"
