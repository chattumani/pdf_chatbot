from langchain_community.chat_message_histories import RedisChatMessageHistory

history = RedisChatMessageHistory(
    session_id="user_123",
    url="redis://localhost:6379"
)

history.add_user_message("Hello")
history.add_ai_message("Hi Manish")

print(history.messages)