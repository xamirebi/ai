import dotenv
import os
from openai import OpenAI
import time
# import tiktoken
from transformers import AutoTokenizer

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [{
            "role": "system",
            "content": "You are a helpful assistant. keep your responses concise and informative and avoid unnecessary details."
        }]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def bot(self, user_input):
        self.messages.append({"role": "user", "content": user_input})
        self.response = self.client.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            temperature=1,
            max_completion_tokens=100,
            stream=True,
            stop=None
        )
        # reply_txt = self.response.choices[0].message.content.strip()
        # self.messages.append({"role": "assistant", "content": reply_txt})

        # self.total_tokens += self.response.usage.total_tokens
        # self.input_tokens += self.response.usage.prompt_tokens
        # self.output_tokens += self.response.usage.completion_tokens
        # return reply_txt
        response_text = ""
        for chunk in self.response:
            if chunk.choices[0].delta.content:
                # Optional: Add a small delay for better streaming effect
                time.sleep(0.05)
                print(chunk.choices[0].delta.content, end="", flush=True)
                response_text += chunk.choices[0].delta.content

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()  # Print a newline after the response is complete
        self.messages.append({"role": "assistant", "content": response_text})
        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained(
            'Qwen/Qwen2.5-7B-Instruct')
        print("Welcome to the chat bot! Type 'exit' or 'quit' to end the conversation.")
        while True:
            user_input = input("You: ")
            if not user_input:
                continue
            if user_input.lower() in ['exit', 'quit']:
                print("Exiting the chat. Goodbye!")
                break
            if user_input.lower().endswith(('.bat', '.ps1', '.exe')) or \
                    'activate' in user_input.lower() and '\\' in user_input:
                print("Ignored (looks like a pasted command).")
                continue
            token_count = len(encoding.encode(user_input))
            print(token_count)
            if self.total_tokens > 300:
                print(
                    f"Total tokens used ({self.total_tokens} tokens) exceeded the limit of 300 tokens. Come back later.")
                break
            if token_count > 10:
                print(
                    f"Input too long ({token_count} tokens). Please limit your input to 1000 tokens.")
                continue
            response = self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(f"{message['role'].capitalize()}: {message['content']}")

        print(f"\nTotal tokens used: {self.total_tokens}")
        # Assuming a cost of $0.05 per token for input and $0.08 per token for output
        print(
            f"Input tokens used: {(self.input_tokens * 0.05 + self.output_tokens * 0.08)/1000000}")
        print(f"Output tokens used: {self.output_tokens}")


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
