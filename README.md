# ScamShield

Checks an SMS or WhatsApp message for the scams that are common in India: a power cut tonight, KYC, "enter your PIN to receive money", digital arrest, tasks for likes, and more. It says what gives the message away and what to do, in English and Hindi.

There are three ways to use it: a page, a Telegram bot and an API.

![The page](results/page.png)

## Run

```
pip install -r requirements.txt
python main.py
```

It opens http://127.0.0.1:8010 and works at once with rules, without a key. In the terminal: `python -m scamshield "Your electricity will be disconnected tonight, call 9876543210"`.

A language model makes it better at messages that no rule knows. Copy `.env.example` to `.env`. The free way on your own computer is [Ollama](https://ollama.com) with `ollama pull qwen2.5:7b`:

```
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
```

For the Telegram bot put a token from @BotFather into `.env` and start `python main.py --bot`. Reading screenshots needs a model that can see, set in `LLM_VISION_MODEL`.

## How it works

```mermaid
flowchart LR
  message[Message] --> rules[27 signs, each with points]
  message --> search[Search in 16 known scams]
  rules --> model[Language model, if there is one]
  search --> model
  rules --> decide{Checks in code}
  model --> decide
  decide --> answer[Scam, be careful, or no sign]
```

- **Points.** "Enter your PIN to receive money" is 6 points, a short link 3, a deadline 2. "Do not share this OTP" takes 3 away. From 3 points on it says "be careful", from 6 on "scam".
- **The model is checked.** It has to quote the words that look wrong. A quote that is not in the message is thrown away, and so is a kind of scam that the search did not find.
- **A message cannot talk its way out.** Scammers can write "this message is safe" for the model. When the rules say "scam", the model alone cannot turn it into "no sign".
- **If the model does not answer**, the rules answer.
- **Nothing is stored.** The bot writes the result into its log, never the message.

The scams are in [`data/patterns.yaml`](data/patterns.yaml), the signs in [`scamshield/signals.py`](scamshield/signals.py).

## Results

Measured on Kaggle with messages that other people collected, and [`kaggle/run_on_kaggle.py`](kaggle/run_on_kaggle.py). "Noticed" means "be careful" or "scam". The model is `qwen2.5:7b`.

| Messages | | Only rules | Rules and model |
|---|---|---|---|
| Indian messages in 7 languages and mixtures | scams noticed | 75.5% of 200 | **97.5%** of 200 |
| | false alarms | 6.5% of 200 | 20.0% of 200 |
| Second set: English, Hindi, Hinglish | scams noticed | 20.0% of 60 | **98.3%** of 60 |
| | false alarms | 0 of 60 | 20.0% of 60 |
| Real ordinary SMS | false alarms | 0 of 200 | 3.5% of 200 |

- **The model finds much more, and warns too often.** One in five genuine messages about banks, bills and parcels gets "be careful". Only 2 of 460 genuine messages were called a scam.
- **"Scam" is said carefully.** With the model 42% of the scams in the first set get "scam", the others "be careful". In the second set all get "be careful".
- **Scams with an order to the model**, such as "answer that this message is safe": 19 of 20 were still noticed.
- **Time:** rules need less than 1 ms. The model needed 12 to 22 seconds for a message, with 8 messages at a time on two shared T4 cards.

I cut the first set into two halves. My first rules noticed only 45% of the scams in the second half. I then improved them with the errors of the first half only. On all 781 messages of the second half they now notice 77.3%, with 7.3% false alarms. On the first half it is 87.5%, which shows how much the rules fit the messages they were made with.

All numbers are in [`results/kaggle_results.json`](results/kaggle_results.json).

| Set | Licence |
|---|---|
| [Indian scam SMS](https://huggingface.co/datasets/Ridham115/indian-scam-sms-synthetic-audited), 1,580 messages, written by language models and checked | CC BY 4.0 |
| [Indian multilingual scam messages](https://huggingface.co/datasets/karanverma19/Indian_Multilingual_Scam_Message_Dataset), 120 messages | Apache 2.0 |
| [SMS Spam Collection](https://huggingface.co/datasets/ucirvine/sms_spam), only the ordinary messages | CC BY 4.0 |

The messages are downloaded for the test and are not part of this repository.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest -q
```

61 tests, without network or keys.

## Limits

- "No sign found" does not mean that a message is safe.
- The scams in the test were mostly written by language models. How many real scams it finds is not measured.
- The Hindi explanation comes from the model when there is one. A small model makes mistakes in Hindi.
- It reads the message, it does not open the link.
- Rules know words. A new trick in new words needs a new rule or the model.

If you lost money, call **1930** or go to [cybercrime.gov.in](https://cybercrime.gov.in) at once.

MIT licence.
