# TillThen: know what you can spend today

A product concept for students who lose track of small daily expenses.

![TillThen mock-up](screenshots/mockup.png)

## 1. Problem
Students make many small payments: food, transport, coffee, printing, subscriptions, shopping and social activities. Each looks harmless, but together they add up. Monthly totals arrive too late to change anything, and logging every purchase in a form feels like work.

## 2. Target user
University students aged about 18 to 25 who live on an allowance or part-time income, use a smartphone and do not want to maintain a spreadsheet.

*Example persona (fictional):* Nimal, a second-year student, receives a monthly allowance and often runs short in the last week.

## 3. Product concept
**TillThen** is a mobile budgeting assistant that answers one question: *"How much can I safely spend today and still last till my next allowance?"*

`Safe to spend today = (balance - upcoming bills - savings goal) / days until next allowance`

Example: (18,400 - 2,400 - 3,000) / 13 = **Rs. 1,000**

The figure is set at the start of each day, and that day's purchases are subtracted from it.

## 4. Key features
| Feature | What it does | Why it helps |
|---|---|---|
| Safe-to-Spend | One daily number | Easier than reading charts |
| Quick log | Type "kottu 650" and it is categorised | Logging takes seconds |
| Small-Leak Detector | Groups repeated small buys | Shows where money slips away |
| Can I Afford It? | Shows the effect of a purchase before you make it | Helps control, not just tracking |
| Subscription radar | Reminds you before renewals | Fewer surprise charges |
| Social split | Records shared costs and who owes whom | Handles group outings |
| Weekly recap | Short plain-language summary with one suggestion | Builds habits without guilt |

**What is new here:** the focus is on the decision *before* spending, in everyday language. This is a design aim; I have not done a market comparison.

## 5. How an LLM would work inside the product
- Turns free text into an item, amount and category
- Explains results and suggests one small change
- Does **not** do the money calculations; ordinary code does, so figures stay consistent
- The user can correct any category, and only the data needed for the task is sent to the model

## 6. Prototype
- `mockup.png`: three key screens
- `prototype.html`: clickable demo of Quick log and Can I Afford It?

The demo uses sample data and keyword rules. It is not connected to an LLM or a bank, and the other features are concept only.

## 7. Development process
1. **Define:** broke the challenge into three needs: understand, control, manage
2. **Ideate:** shaped the concept around a daily safe-to-spend number
3. **Prioritise:** chose features that reduce effort or support a decision
4. **Prototype:** produced the mock-up and clickable demo
5. **Review:** identified the limitations below

## 8. How LLMs were used
I used Claude (by Anthropic) as a product-development partner. From the challenge brief, it drafted the concept, name, target user, features, write-up, mock-up and demo code.

Starting prompt: the challenge brief, with a request to create an answer for my GitHub portfolio.

**My review and changes:** _[Add what you checked, changed or rejected, and why.]_

## 9. Limitations and next steps
- No user research or usability testing yet: interview 5 to 8 students
- Manual logging can be forgotten: test reminders and receipt scanning
- Irregular income needs a different calculation
- Financial data needs consent, encryption and a delete option
