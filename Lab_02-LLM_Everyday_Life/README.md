# Lab 02 - AI in Everyday Challenges

## Laboratory session

**Lab:** 02 - Using an LLM as a product-development partner  
**Challenge:** Designing a solution to an everyday student problem  
**Product:** TillThen - a student budgeting assistant  
**LLM used:** Claude (Anthropic)

## Objective

The aim of this activity was to use an LLM to help develop a product idea for a real problem students face. I used it to explore ideas, develop the product concept and features, and prepare a visual mock-up. I also had to review the suggestions instead of accepting everything the LLM produced.

## Tasks and implementation

### 1. Initial idea generation

I started by using the challenge brief to ask the LLM for product ideas related to student life. This gave me a starting point, but the ideas needed to be narrowed down into something with a clear user, purpose and set of features.

The original prompt and the complete first response were not saved as separate files, so I have not reproduced them here.

### 2. Improving the direction

I developed the idea around a problem that is easy for students to experience: losing track of small daily expenses and running short of money before the next allowance. I focused the product on giving the student a simple daily spending amount rather than making them work through complicated budgets or charts.

### 3. Choosing the product

I chose **TillThen** because it gives the user a clear answer to a practical question: how much can I spend today and still make my money last until the next allowance?

### 4. Developing the concept

The concept was developed around these features:

- **Safe-to-Spend:** shows one suggested amount available to spend that day.
- **Quick log:** lets the user enter an expense in a short format, such as `kottu 650`.
- **Small-Leak Detector:** identifies repeated small purchases that add up.
- **Can I Afford It?:** shows how a planned purchase would affect the remaining budget.
- **Subscription radar:** reminds the user about upcoming subscription renewals.
- **Social split:** keeps track of shared expenses and who owes money.
- **Weekly recap:** gives a short summary and a practical suggestion.

The concept uses a simple calculation for the budget amount:

`Safe to spend today = (balance - upcoming bills - savings goal) / days until next allowance`

For example, if the balance is Rs. 18,400, upcoming bills are Rs. 2,400, the savings goal is Rs. 3,000 and there are 13 days until the next allowance, the daily amount is Rs. 1,000.

### 5. Mock-up and prototype

The visual mock-up is included in the `screenshots` folder. The group activity folder also contains a copy of the mock-up and a small HTML prototype.

The prototype demonstrates two interactions:

- Adding an expense using the Quick log field.
- Entering a price to check its effect on the remaining budget.

The prototype uses sample values and basic keyword rules. It is not connected to an actual LLM, bank account or live financial data. The other proposed features are part of the product concept and are not implemented in this demo.

### 6. Group activity

The group activity materials are in [`group-activity/`](group-activity/).

Group members:
- Rajapaksha Rajapaksha - 10967064
- Manchanayaka Gimhani - 10967083
- Vidath Alahakoon - 10967074

## Results and evidence

### The product

TillThen is a budgeting assistant concept for university students who want to manage their money without maintaining a detailed spreadsheet. Its main feature is a daily Safe-to-Spend amount, supported by quick expense logging and a purchase affordability check.

### Mock-up

![TillThen mock-up](screenshots/mockup.png)

### Group activity files

- [Group activity README](group-activity/README.md)
- [Group members](group-activity/Group-members.md)
- [Clickable HTML prototype](group-activity/prototype.html)
- [Group activity mock-up](group-activity/mockup.png)

## Observations

The most useful part of the idea was keeping the main result simple. A student can understand a daily spending amount more quickly than a long list of financial information. The Quick log and Can I Afford It? features also support decisions at the time money is spent.

Using an LLM helped me develop the concept and consider features I might not have thought of at first. However, some suggestions needed to be narrowed down. I kept the features that supported the main purpose instead of making the first version too complicated.

The prototype is only an early demonstration. It uses fixed sample data and simple rules, so it does not show whether the product would work accurately with real student spending.

## Learning outcomes

From this lab, I practised:

- Giving an LLM a product-development task and using its response as a starting point.
- Narrowing a broad problem into a specific product idea.
- Considering the target user and the features that would be useful to them.
- Reviewing LLM suggestions and making my own decisions about what to keep.
- Communicating an idea through a mock-up and a simple clickable prototype.
- Identifying the difference between a product concept and a working, tested application.

## Limitations and possible improvements

- The idea has not yet been tested with actual students.
- The prototype uses sample data and does not save expenses after the page is closed.
- The prototype uses simple keyword rules rather than an LLM to categorise expenses.
- Irregular allowances and income would need a more flexible budgeting calculation.
- A real version would need to protect financial information and explain how user data is stored and used.

A useful next step would be to ask a small group of students to try the prototype and give feedback before developing more features.
