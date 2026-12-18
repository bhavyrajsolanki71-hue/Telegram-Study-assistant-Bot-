"""
Telegram chatbot with FREE Gemini replies + extra features.

Setup:
    pip install "python-telegram-bot[job-queue]" google-genai
    export TELEGRAM_BOT_TOKEN="123456:ABC..."   # from @BotFather
    export GEMINI_API_KEY="..."                 # free key from aistudio.google.com
    export ALLOWED_USERS="12345,67890"          # optional; empty = anyone
    python bot.py

Commands:
    /start /help          show help
    /mode [name]          switch personality (default, tutor, concise, coder)
    /note <text>          save a note        /notes   list     /delnote <n>  delete
    /remind <min> <text>  reminder, e.g. /remind 30 call mom
    /whoami               show your Telegram user ID
    /reset                clear conversation
    Send a photo (with optional caption) and the bot will describe/answer about it.
"""
import os
import json
import logging
from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ContextTypes, filters,
)

logging.basicConfig(level=logging.INFO)

MODEL = "gemini-flash-latest"  # if it errors, pick a Flash model listed in AI Studio
MAX_HISTORY = 20
DATA_FILE = "bot_data.json"
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_USERS", "").split(",") if x.strip()}

MODES = {
    "default": "You are a friendly, concise assistant chatting inside Telegram.",
    "tutor": "You are a patient tutor. Explain step by step, use simple examples, "
             "and check understanding with a short question at the end.",
    "concise": "Answer in as few words as possible. No preamble.",
    "coder": "You are a senior software engineer. Give working code in fenced blocks "
             "and brief explanations.",
}

client = genai.Client()  # reads GEMINI_API_KEY
histories: dict[int, list[dict]] = {}


# ---------- persistence (notes + chosen mode, per user) ----------
def load_data() -> dict:
    try:
        with open(DATA_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_data(data: dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)


def user_data(uid: int) -> dict:
    data = load_data()
    return data.setdefault(str(uid), {"mode": "default", "notes": []}), data


# ---------- helpers ----------
def allowed(update: Update) -> bool:
    return not ALLOWED or update.effective_user.id in ALLOWED


async def send_long(update: Update, text: str):
    """Telegram caps messages at 4096 chars, so split long replies."""
    for i in range(0, len(text), 4000):
        await update.message.reply_text(text[i:i + 4000])


async def ask_ai(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str, image: bytes | None = None):
    chat_id = update.effective_chat.id
    ud, _ = user_data(update.effective_user.id)
    history = histories.setdefault(chat_id, [])
    history.append({"role": "user", "content": ("[image] " if image else "") + text})
    del history[:-MAX_HISTORY]
    while history and history[0]["role"] != "user":
        history.pop(0)

    # Gemini calls the assistant role "model"
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]
    if image:  # attach the image to the latest user message
        contents[-1].parts.append(types.Part.from_bytes(data=image, mime_type="image/jpeg"))

    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=MODES.get(ud["mode"], MODES["default"]),
                max_output_tokens=1000,
            ),
        )
        reply = response.text or "(no answer)"
    except Exception:
        logging.exception("API error")
        history.pop()
        await update.message.reply_text("Sorry, something went wrong (maybe the free limit was hit). Try again in a minute.")
        return

    history.append({"role": "assistant", "content": reply})
    await send_long(update, reply)


# ---------- commands ----------
async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    await update.message.reply_text(
        "Commands:\n"
        "/mode [default|tutor|concise|coder] - change personality\n"
        "/note <text> - save a note\n"
        "/notes - list notes\n"
        "/delnote <n> - delete a note\n"
        "/remind <minutes> <text> - set a reminder\n"
        "/whoami - show your user ID\n"
        "/reset - clear conversation\n\n"
        "You can also send a photo and ask about it."
    )


async def whoami(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Your user ID: {update.effective_user.id}")


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Conversation cleared.")


async def mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    ud, data = user_data(update.effective_user.id)
    if not context.args or context.args[0] not in MODES:
        await update.message.reply_text(
            f"Current mode: {ud['mode']}\nOptions: {', '.join(MODES)}")
        return
    ud["mode"] = context.args[0]
    data[str(update.effective_user.id)] = ud
    save_data(data)
    await update.message.reply_text(f"Mode set to {ud['mode']}.")


async def note(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    text = " ".join(context.args).strip()
    if not text:
        await update.message.reply_text("Usage: /note <text>")
        return
    ud, data = user_data(update.effective_user.id)
    ud["notes"].append(text)
    data[str(update.effective_user.id)] = ud
    save_data(data)
    await update.message.reply_text(f"Saved as note #{len(ud['notes'])}.")


async def notes(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    ud, _ = user_data(update.effective_user.id)
    if not ud["notes"]:
        await update.message.reply_text("No notes yet. Add one with /note <text>.")
        return
    await send_long(update, "\n".join(f"{i}. {n}" for i, n in enumerate(ud["notes"], 1)))


async def delnote(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    ud, data = user_data(update.effective_user.id)
    try:
        idx = int(context.args[0]) - 1
        removed = ud["notes"].pop(idx)
    except (IndexError, ValueError):
        await update.message.reply_text("Usage: /delnote <number>")
        return
    data[str(update.effective_user.id)] = ud
    save_data(data)
    await update.message.reply_text(f"Deleted: {removed}")


async def reminder_fired(context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(context.job.chat_id, f"Reminder: {context.job.data}")


async def remind(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    try:
        minutes = float(context.args[0])
        text = " ".join(context.args[1:]).strip()
        assert text and minutes > 0
    except (IndexError, ValueError, AssertionError):
        await update.message.reply_text("Usage: /remind <minutes> <text>")
        return
    context.job_queue.run_once(
        reminder_fired, when=minutes * 60,
        chat_id=update.effective_chat.id, data=text)
    await update.message.reply_text(f"I'll remind you in {minutes:g} min.")


# ---------- message handlers ----------
async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    await ask_ai(update, context, update.message.text)


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    photo = await update.message.photo[-1].get_file()
    image = bytes(await photo.download_as_bytearray())
    await ask_ai(update, context, update.message.caption or "Describe this image.", image)


def main():
    app = ApplicationBuilder().token(os.environ["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(CommandHandler(["start", "help"], help_cmd))
    app.add_handler(CommandHandler("whoami", whoami))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("mode", mode))
    app.add_handler(CommandHandler("note", note))
    app.add_handler(CommandHandler("notes", notes))
    app.add_handler(CommandHandler("delnote", delnote))
    app.add_handler(CommandHandler("remind", remind))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()


if __name__ == "__main__":
    main()
