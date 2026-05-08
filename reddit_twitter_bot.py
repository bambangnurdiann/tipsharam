"""
Reddit → Gemini → Twitter Pipeline
====================================
Scrape tips from r/UnethicalLifeProTips,
curate with Gemini AI, post to Twitter (free tier).

Dependencies:
    pip install praw google-generativeai tweepy python-dotenv schedule

Setup:
    Isi file .env dengan kredensial kamu (lihat bagian CONFIG di bawah)
"""

import os
import json
import time
import schedule
import logging
from datetime import datetime
from dotenv import load_dotenv

import praw
import google.generativeai as genai
import tweepy

# ──────────────────────────────────────────
# CONFIG — isi di file .env
# ──────────────────────────────────────────
# REDDIT_CLIENT_ID=...
# REDDIT_CLIENT_SECRET=...
# REDDIT_USER_AGENT=UnethicalTipsBot/1.0
#
# GEMINI_API_KEY=...          ← gratis di aistudio.google.com
#
# TWITTER_BEARER_TOKEN=...
# TWITTER_API_KEY=...
# TWITTER_API_SECRET=...
# TWITTER_ACCESS_TOKEN=...
# TWITTER_ACCESS_SECRET=...
# ──────────────────────────────────────────

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Track posted IDs supaya tidak double post
POSTED_IDS_FILE = "posted_ids.json"


# ══════════════════════════════════════════
# 1. REDDIT SCRAPER
# ══════════════════════════════════════════

def init_reddit():
    return praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT", "UnethicalTipsBot/1.0")
    )


def load_posted_ids() -> set:
    if os.path.exists(POSTED_IDS_FILE):
        with open(POSTED_IDS_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_posted_id(post_id: str):
    ids = load_posted_ids()
    ids.add(post_id)
    with open(POSTED_IDS_FILE, "w") as f:
        json.dump(list(ids), f)


def get_top_comments(post, max_comments: int = 5, min_score: int = 50) -> list[dict]:
    """
    Ambil top comments dari sebuah post.
    Berguna untuk post yang berupa pertanyaan — tips-nya ada di komentar.
    """
    post.comments.replace_more(limit=0)  # skip "load more comments"
    comments = []

    for comment in post.comments[:max_comments]:
        if not hasattr(comment, "body"):
            continue
        if comment.score < min_score:
            continue
        if comment.body in ("[deleted]", "[removed]"):
            continue

        comments.append({
            "body": comment.body[:300],  # batasi panjang komentar
            "score": comment.score
        })

    return comments


def is_question_post(title: str) -> bool:
    """
    Deteksi apakah post berupa pertanyaan (tips-nya kemungkinan di komentar).
    """
    question_signals = ["?", "how to", "how do", "what's", "what is", "anyone know", "tips for", "help"]
    title_lower = title.lower()
    return any(signal in title_lower for signal in question_signals)


def scrape_tips(limit: int = 50, sort: str = "top", time_filter: str = "week") -> list[dict]:
    """
    Ambil top posts dari r/UnethicalLifeProTips beserta top comments-nya.
    - Post biasa: ambil judul + body
    - Post pertanyaan: ambil judul + top comments (tips ada di sana)

    sort: 'top' | 'hot' | 'new'
    time_filter: 'day' | 'week' | 'month' (hanya berlaku untuk sort='top')
    """
    reddit = init_reddit()
    subreddit = reddit.subreddit("UnethicalLifeProTips")
    posted_ids = load_posted_ids()

    posts = []
    feed = getattr(subreddit, sort)
    kwargs = {"limit": limit}
    if sort == "top":
        kwargs["time_filter"] = time_filter

    for post in feed(**kwargs):
        if post.id in posted_ids:
            continue  # skip yang sudah dipost
        if post.score < 300:
            continue  # filter upvote rendah
        if post.over_18:
            continue  # skip NSFW

        is_question = is_question_post(post.title)
        body = post.selftext.strip() if post.selftext else ""

        # Kalau post pertanyaan, ambil top comments sebagai sumber tips
        top_comments = []
        if is_question or not body:
            top_comments = get_top_comments(post, max_comments=5, min_score=50)

        # Skip post pertanyaan yang tidak punya komentar berguna
        if is_question and not top_comments:
            continue

        posts.append({
            "id": post.id,
            "title": post.title,
            "body": body if not is_question else "",  # body biasanya kosong untuk pertanyaan
            "score": post.score,
            "is_question": is_question,
            "top_comments": top_comments,
            "url": f"https://reddit.com{post.permalink}"
        })

    log.info(f"Scraped {len(posts)} new posts from Reddit")
    return posts


# ══════════════════════════════════════════
# 2. GEMINI CURATOR
# ══════════════════════════════════════════

SYSTEM_PROMPT = """
You are a social media content curator for a Twitter account about life hacks and clever tips.
Your audience is Indonesian Twitter users who enjoy witty, relatable content.

You will receive a list of Reddit posts. Each post can be one of two types:
1. DIRECT TIP — post title/body already contains the tip
2. QUESTION POST — post is asking something, and the real tips are in the comments

Your job:
- Evaluate BOTH the post title AND the comments (if any) as potential tip sources
- For question posts, the best tip often comes from a top comment, not the title
- Select the BEST 3-5 tips total across all posts
- Rewrite them into engaging tweets in INDONESIAN (mix with English is fine)
- Make them punchy, relatable, and slightly cheeky — not harmful or illegal
- Each tweet must be under 260 characters
- Add 1-2 relevant emojis per tweet
- DO NOT add hashtags unless extremely relevant

Respond ONLY with a valid JSON array. No preamble, no markdown backticks.
Format:
[
  {
    "source_title": "judul post Reddit asli",
    "source_type": "post | comment",
    "original": "teks asli yang dijadikan tweet (judul atau komentar)",
    "tweet": "formatted tweet in Indonesian here",
    "category": "shopping | tech | social | productivity | finance"
  }
]
"""


def build_gemini_input(posts: list[dict]) -> str:
    """
    Format posts + comments jadi teks yang mudah dibaca Gemini.
    """
    lines = []
    for i, p in enumerate(posts[:25], 1):  # max 25 posts
        lines.append(f"\n[{i}] POST (👍 {p['score']}): {p['title']}")

        if p.get("body"):
            lines.append(f"    Body: {p['body'][:200]}")

        if p.get("is_question"):
            lines.append(f"    ⚠️ Ini post pertanyaan — tips ada di komentar:")

        for j, c in enumerate(p.get("top_comments", []), 1):
            lines.append(f"    💬 Komentar {j} (👍 {c['score']}): {c['body']}")

    return "\n".join(lines)


def curate_with_gemini(posts: list[dict]) -> list[dict]:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel(
        model_name="gemini-1.5-flash",  # gratis, cepat
        system_instruction=SYSTEM_PROMPT
    )

    tips_text = build_gemini_input(posts)

    prompt = f"""
Berikut daftar posts dari Reddit r/UnethicalLifeProTips.
Beberapa adalah tips langsung, beberapa adalah pertanyaan dengan tips di komentar.
Pilih yang paling menarik dan format untuk Twitter:

{tips_text}

Ingat: output hanya JSON array, tidak ada teks lain.
"""

    try:
        response = model.generate_content(prompt)
        raw = response.text.strip()

        # Bersihkan kalau ada markdown fence
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        curated = json.loads(raw.strip())
        log.info(f"Gemini selected {len(curated)} tips")
        return curated

    except Exception as e:
        log.error(f"Gemini error: {e}")
        return []


# ══════════════════════════════════════════
# 3. TWITTER POSTER (Free Tier — v2 API)
# ══════════════════════════════════════════
# Free tier Twitter API: 1.500 tweets/bulan write access
# Daftar di: developer.twitter.com

def init_twitter() -> tweepy.Client:
    return tweepy.Client(
        bearer_token=os.getenv("TWITTER_BEARER_TOKEN"),
        consumer_key=os.getenv("TWITTER_API_KEY"),
        consumer_secret=os.getenv("TWITTER_API_SECRET"),
        access_token=os.getenv("TWITTER_ACCESS_TOKEN"),
        access_token_secret=os.getenv("TWITTER_ACCESS_SECRET"),
        wait_on_rate_limit=True
    )


def post_tweet(text: str, dry_run: bool = False) -> bool:
    """
    Post ke Twitter. Set dry_run=True untuk preview tanpa posting.
    """
    if dry_run:
        log.info(f"[DRY RUN] Would tweet: {text}")
        return True

    try:
        client = init_twitter()
        response = client.create_tweet(text=text)
        tweet_id = response.data["id"]
        log.info(f"✅ Tweet posted: https://twitter.com/i/web/status/{tweet_id}")
        return True
    except tweepy.TweepyException as e:
        log.error(f"Twitter error: {e}")
        return False


# ══════════════════════════════════════════
# 4. MAIN PIPELINE
# ══════════════════════════════════════════

def run_pipeline(
    dry_run: bool = False,
    post_delay_seconds: int = 300,  # jeda 5 menit antar tweet
    max_posts: int = 3              # max tweet per run
):
    """
    Full pipeline: Scrape → Curate → Post
    
    dry_run=True  → preview saja, tidak posting
    dry_run=False → posting langsung ke Twitter
    """
    log.info("🚀 Pipeline started")

    # Step 1: Scrape Reddit
    posts = scrape_tips(limit=50, sort="top", time_filter="week")
    if not posts:
        log.warning("No new posts found. Exiting.")
        return

    # Step 2: Curate dengan Gemini
    curated = curate_with_gemini(posts)
    if not curated:
        log.warning("Gemini returned no results. Exiting.")
        return

    # Step 3: Post ke Twitter
    posted_count = 0
    for item in curated[:max_posts]:
        tweet_text = item.get("tweet", "")
        original_title = item.get("original", "")

        if len(tweet_text) > 280:
            tweet_text = tweet_text[:277] + "..."

        print(f"\n{'='*50}")
        print(f"📌 Original : {original_title}")
        print(f"🐦 Tweet    : {tweet_text}")
        print(f"📂 Category : {item.get('category', '-')}")
        print(f"{'='*50}")

        success = post_tweet(tweet_text, dry_run=dry_run)

        if success:
            # Tandai post Reddit sebagai sudah digunakan
            matched = next((p for p in posts if p["title"] == original_title), None)
            if matched:
                save_posted_id(matched["id"])
            posted_count += 1

            # Jeda antar tweet supaya tidak kena rate limit
            if posted_count < max_posts:
                log.info(f"Waiting {post_delay_seconds}s before next tweet...")
                time.sleep(post_delay_seconds)

    log.info(f"✅ Pipeline done. Posted {posted_count} tweets.")


# ══════════════════════════════════════════
# 5. SCHEDULER (opsional)
# ══════════════════════════════════════════

def start_scheduler():
    """
    Jalankan pipeline otomatis sesuai jadwal.
    Sesuaikan schedule di bawah sesuai kebutuhan.
    """
    log.info("📅 Scheduler started")

    # Contoh: posting 2x sehari
    schedule.every().day.at("09:00").do(run_pipeline, dry_run=False, max_posts=2)
    schedule.every().day.at("19:00").do(run_pipeline, dry_run=False, max_posts=2)

    while True:
        schedule.run_pending()
        time.sleep(60)


# ══════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "preview"

    if mode == "preview":
        # Lihat hasil tanpa posting
        run_pipeline(dry_run=True)

    elif mode == "post":
        # Posting langsung sekarang
        run_pipeline(dry_run=False, max_posts=3)

    elif mode == "schedule":
        # Jalankan scheduler otomatis
        start_scheduler()

    else:
        print("Usage: python reddit_twitter_bot.py [preview|post|schedule]")
