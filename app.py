import re
import sqlite3
import time

import pandas as pd
import streamlit as st

MODEL = "gemini-3.1-flash-lite"
MISSING = ["profit", "margin", "cost", "expense", "stock", "inventory"]
SCHEMA = """
orders(order_id, order_status, order_purchase_timestamp,
       order_delivered_customer_date, order_estimated_delivery_date)
order_items(order_id, product_id, price)
products(product_id, category)   -- category names are in English
reviews(order_id, review_score)
"""

MONTHLY = """
SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month,
       COUNT(DISTINCT o.order_id) AS orders, ROUND(SUM(i.price)) AS sales
FROM orders o JOIN order_items i ON o.order_id = i.order_id
WHERE o.order_status = 'delivered' AND o.order_purchase_timestamp >= '2017-01'
GROUP BY month ORDER BY month
"""
CATEGORIES = """
SELECT p.category, ROUND(SUM(i.price)) AS sales
FROM order_items i
JOIN orders o ON i.order_id = o.order_id
JOIN products p ON i.product_id = p.product_id
WHERE o.order_status = 'delivered' AND p.category IS NOT NULL
GROUP BY p.category ORDER BY sales DESC LIMIT 5
"""
DAYS = """
SELECT ROUND(AVG(julianday(order_delivered_customer_date)
             - julianday(order_purchase_timestamp)), 1) AS days
FROM orders WHERE order_status = 'delivered'
"""
RATINGS = """
SELECT CASE WHEN date(o.order_delivered_customer_date)
               > date(o.order_estimated_delivery_date)
            THEN 'Late' ELSE 'On time' END AS delivery,
       COUNT(*) AS reviews, ROUND(AVG(r.review_score), 2) AS avg_rating
FROM orders o JOIN reviews r ON o.order_id = r.order_id
WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
GROUP BY delivery
"""


def allow_only_reading(action, *args):
    ok = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
    return sqlite3.SQLITE_OK if action in ok else sqlite3.SQLITE_DENY


def run(sql, limit=200):
    """Run one read-only query, stopping it if it takes too long."""
    db = sqlite3.connect("file:web.db?mode=ro", uri=True)
    db.set_authorizer(allow_only_reading)
    start = time.time()
    db.set_progress_handler(lambda: time.time() - start > 10, 10000)
    try:
        cursor = db.execute(sql)
        columns = [c[0] for c in cursor.description]
        return pd.DataFrame(cursor.fetchmany(limit), columns=columns)
    finally:
        db.close()


@st.cache_data
def load():
    return run(MONTHLY), run(CATEGORIES), run(DAYS), run(RATINGS)


def ai(prompt):
    from google import genai

    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    return client.models.generate_content(model=MODEL, contents=prompt).text


def numbers(text):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


st.set_page_config(page_title="AI Business Intelligence Agent", page_icon="📊", layout="wide")
st.title("📊 AI Business Intelligence & Reporting Agent")
st.caption("Olist Brazilian e-commerce data, delivered orders, amounts in reais (BRL).")

monthly, categories, days, ratings = load()
monthly["change_percent"] = (monthly["sales"].pct_change() * 100).round(1)
rating = ratings.set_index("delivery")["avg_rating"]

a, b, c, d = st.columns(4)
a.metric("Sales since 2017", f"{monthly['sales'].sum():,.0f}")
b.metric("Avg delivery days", f"{days.iloc[0, 0]}")
c.metric("Rating: on time", f"{rating['On time']:.2f}")
d.metric("Rating: late", f"{rating['Late']:.2f}")

st.subheader("Monthly sales")
st.line_chart(monthly, x="month", y="sales")
st.write("**Big changes (more than 20% from the month before)**")
st.dataframe(monthly[monthly["change_percent"].abs() > 20], hide_index=True)

st.subheader("Top 5 categories")
st.bar_chart(categories, x="category", y="sales", horizontal=True, sort="-sales")

st.subheader("📝 AI report")
if st.button("Write report"):
    facts = (
        f"Monthly sales:\n{monthly.to_string(index=False)}\n\n"
        f"Top categories:\n{categories.to_string(index=False)}\n\n"
        f"Average delivery days: {days.iloc[0, 0]}\n\n"
        f"Ratings:\n{ratings.to_string(index=False)}"
    )
    try:
        report = ai(
            "You are a business analyst. Write a short report for a manager with these "
            "headings: Summary, Sales, Products, Delivery, Recommended actions. Use ONLY "
            "the facts below. Do not invent numbers or reasons. The data ends in "
            f"August 2018.\n\n{facts}"
        )
        st.session_state["report"] = report
        st.session_state["unknown"] = sorted(n for n in numbers(report) - numbers(facts) if n > 10)
    except Exception as error:
        st.error(f"The AI is not available right now ({type(error).__name__}).")

if "report" in st.session_state:
    st.markdown(st.session_state["report"])
    if st.session_state["unknown"]:
        st.warning(f"Check these numbers, not found in the data: {st.session_state['unknown']}")
    else:
        st.caption("No unfamiliar numbers above 10 found. A person should still read it.")
    st.download_button("Download report", st.session_state["report"], "business_report.md")

st.subheader("💬 Ask your data")
with st.form("ask"):
    question = st.text_input("Question", "Which 5 product categories had the highest sales?")
    asked = st.form_submit_button("Ask")

if asked:
    missing = [w for w in MISSING if w in question.lower()]
    if missing:
        st.warning(f"I can't answer this: the data has no {', '.join(missing)} information.")
    elif st.session_state.get("count", 0) >= 10:
        st.warning("Question limit reached for this visit.")
    else:
        st.session_state["count"] = st.session_state.get("count", 0) + 1
        try:
            sql = ai(
                "Write one SQLite SELECT query that answers the question. Return only the "
                "SQL. Sales means SUM(order_items.price) for orders with order_status = "
                "'delivered'. If the tables cannot answer it, return only NO_ANSWER.\n"
                f"Tables:{SCHEMA}\nQuestion: {question[:300]}"
            )
            sql = sql.replace("```sql", "").replace("```", "").strip()
            if sql.startswith("NO_ANSWER"):
                st.warning("The data cannot answer this question.")
            elif not sql.lower().startswith(("select", "with")):
                st.error("Blocked: only reading is allowed.")
            else:
                st.dataframe(run(sql), hide_index=True)
                st.write("SQL used (please check it):")
                st.code(sql, language="sql")
        except Exception as error:
            st.error(f"I could not answer that ({type(error).__name__}).")
