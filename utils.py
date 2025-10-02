def build_prompt(prompt_text, style='function_only'):
    if style == 'function_only':
        return prompt_text + ''
    return prompt_text