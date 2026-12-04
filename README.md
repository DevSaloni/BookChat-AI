# BookChat AI

Chat with your PDF books using grounded answers, page citations, and a per-chat book selector.

![BookChat AI full website screenshot](./bookchat-ai-home.png)

## Features

- Upload and index one or more PDF books.
- Ask questions across your library or choose a single reference book for a chat.
- Get source books and page numbers with answers.
- Use suggested questions to start a conversation.
- Keep recent chats and their selected reference book across app refreshes.

## Requirements

- Python 3.10 or later
- A Google Gemini API key

## Setup on Windows

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Gemini API key to `.env`:

```text
GOOGLE_API_KEY=your_api_key
```

Start the app:

```powershell
streamlit run app.py
```
