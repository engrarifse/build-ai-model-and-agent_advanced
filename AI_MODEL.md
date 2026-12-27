# How to build an AI model from scratch

An AI model is a program that learned from examples. It gets an input, for example a picture, and gives an answer, for example a number. This guide builds a small one, tests it and documents it. All results are measured.

![Eight steps: purpose, data, simple model, training, test, export, run, watch. If the test is not met, the way goes back to the training](docs/model_steps.png)

The test in step 5 decides. If one limit is not met, you go back and do not release the model.

## 1. Purpose and requirements

Write down what the model must do before you write any code. Then nobody can change the goal later to fit the result.

The example in this guide: **a program reads handwritten digits from a form. If it is not sure, a person reads the digit.**

Answer these questions first:

- Who uses the answer, and what happens if it is wrong?
- Is a simple rule enough? If yes, do not build a model.
- Is there data with the right answers?
- What does the program do when the model is not sure?

Then give each requirement a number and a limit that can be measured.

| Number | Requirement | Limit |
| --- | --- | --- |
| MODEL-001 | Digits read right | at least 95 % |
| MODEL-002 | Right for the worst digit | at least 90 % |
| MODEL-003 | Wrong, and not given to a person | at most 1 % |
| MODEL-004 | Given to a person | at most 15 % |
| MODEL-005 | Right with noise in the picture | at least 90 % |
| MODEL-006 | Time for one digit | at most 10 ms |

MODEL-003 matters most here. A digit that goes to a person costs some seconds. A wrong digit that nobody sees can cost much more.

## 2. Data

Split the data into three parts and keep them apart until the end.

| Part | Pictures | Used for |
| --- | --- | --- |
| Training | 1078 | The model learns from them |
| Check | 359 | You choose the best version |
| Test | 360 | One final test |

The example uses 1797 small pictures of digits, 8 × 8 pixels each, from [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Nothing must be downloaded.

```python
def load():
    digits = load_digits()
    x = (digits.images / 16).astype(np.float32)[:, None]   # 0 is white, 1 is black
    y = digits.target.astype(np.int64)
    a, b = int(0.6 * len(y)), int(0.8 * len(y))
    return {"train": (x[:a], y[:a]), "check": (x[a:b], y[a:b]), "test": (x[b:], y[b:])}
```

### Do not mix similar pictures

Only 13 people wrote these digits. If all pictures are mixed before the split, the same handwriting can be in the training and in the test. Then the test is too easy.

| Model | Mixed before the split | Split in the order of the file |
| --- | --- | --- |
| Simple model | 98.1 % right | 89.2 % right |
| Neural network, average of 5 trainings | 98.4 % right | 96.5 % right |

The lower numbers are the honest ones. Split real data by person, machine or day, so the test shows something new.

### Before you train

- Look at 50 pictures yourself. Are the labels right?
- Are there enough examples of each class?
- Are pictures double or broken?
- May you use the data? Think of personal data and licenses.

## 3. A simple model first

Train the simplest model that can work. It shows if the neural network is worth the effort.

```python
simple = LogisticRegression(max_iter=2000).fit(train_x, train_y)
```

The simple model has 95.5 % of the check pictures right. The network below has 99.7 %, so it is worth it here.

## 4. Train the network

The network looks at small parts of the picture first, then at the whole form, and gives one score for each digit.

```python
def network():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),       # finds lines and edges
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),      # finds curves and corners
        nn.MaxPool2d(2),                                 # makes the picture smaller
        nn.Flatten(), nn.Dropout(0.3),                   # against learning by heart
        nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
        nn.Linear(64, 10))                               # one score for each digit
```

The training repeats four steps: give an answer, measure the error, find out which numbers in the network caused it, and change them a little.

```python
for part in torch.randperm(len(x)).split(64):
    loss = nn.functional.cross_entropy(model(moved(x[part])), y[part])
    learner.zero_grad()
    loss.backward()
    learner.step()
```

`moved` shifts each picture by up to one pixel. So the network learns the form of a digit and not its place.

![The error falls fast and is lowest in training round 33](docs/model_training.png)

Keep the round with the lowest error on the check pictures, not the last round. If the training error falls and the check error rises, the model learns by heart. Then use more data or a smaller network.

## 5. Test against the requirements

The model meets 5 of 6 requirements, so it is **not released yet**.

| Number | Requirement | Limit | Measured | Result |
| --- | --- | --- | --- | --- |
| MODEL-001 | Digits read right | at least 95 % | 96.7 % | met |
| MODEL-002 | Right for the worst digit | at least 90 % | 87.9 % | **not met** |
| MODEL-003 | Wrong, and not given to a person | at most 1 % | 0.0 % | met |
| MODEL-004 | Given to a person | at most 15 % | 10.0 % | met |
| MODEL-005 | Right with noise in the picture | at least 90 % | 92.2 % | met |
| MODEL-006 | Time for one digit | at most 10 ms | 0.05 ms | met |

The average of 96.7 % looks good and hides the weak digit.

![Right answers for each digit: only the digit 8 is below the limit of 90 percent](docs/model_digits.png)

All 12 wrong answers were below 90 % sure, so all of them would go to a person. That is why MODEL-003 is met.

**What to do now:** collect more pictures of the digit 8, train again and test with new pictures. Do not change the limit after the test. If you test again and again with the same pictures, you slowly fit the model to them.

A model also needs normal software tests:

| Test | Finds |
| --- | --- |
| No picture is in two parts | A test that is too easy |
| The network can learn 5 pictures by heart | Mistakes in the training |
| The exported model gives the same answers | Mistakes in the export |
| Wrong input is refused | Crashes in real use |
| An empty picture goes to a person | A model that always finds something |

## 6. Export

Save the finished model as ONNX. It then runs without PyTorch, also in other languages and on other machines.

```python
torch.onnx.export(model, torch.zeros(1, 1, 8, 8), "digits.onnx")
```

## 7. Run it as a service

The service checks the input, asks the model and says if a person must look at the digit.

```python
@app.post("/read")
def read(picture: Picture):
    digit, sure = reader.read([[picture.pixels]])
    return {"digit": int(digit[0]), "sure": round(float(sure[0]), 3),
            "ask_a_person": bool(sure[0] < SURE), "version": "1.0"}
```

These commands do everything on Windows. The code is in the folder [model](model).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python check.py
python -m pytest
uvicorn serve:app
```

The service has a test page at http://127.0.0.1:8000/docs. Your numbers can be a little different from this guide.

## 8. Watch it in real use

A model does not change, but the world around it does. Check these values every day or week:

| Value | Sign of a problem |
| --- | --- |
| Share given to a person | It rises: the pictures look different from before |
| Average darkness of the pictures | It changes: perhaps there is a new scanner |
| Digits that people corrected | They show the real error, and they are new training data |
| Time and failed requests | They rise: a problem of the server |

## Documentation: the model card

One page belongs to each model. This is the card of the example. An empty one is in [templates/model_card.md](templates/model_card.md).

| Point | Digit reader 1.0 |
| --- | --- |
| Purpose | Reads single handwritten digits from forms |
| Not made for | Letters, whole numbers, photos |
| Data | 1797 pictures from scikit-learn, written by 13 people |
| Split | 60 % training, 20 % check, 20 % test, in the order of the file |
| Model | Neural network with 2 convolution layers, made with PyTorch, saved as ONNX |
| Result | 96.7 % right, 5 of 6 requirements met |
| Known weakness | Digit 8: 87.9 % right |
| When not sure | Below 90 %, a person reads the digit |
| State | Not released. More pictures of the digit 8 are necessary |
| Responsible person | Write the name here |

## Checklist

- [ ] The purpose and what happens after a wrong answer are written down
- [ ] Each requirement has a number and a limit, before the training starts
- [ ] Training, check and test data are apart, also by person, machine or day
- [ ] A simple model is measured first
- [ ] The best round comes from the check data
- [ ] The final test uses data that the model has never seen
- [ ] Each class is measured, and not only the average
- [ ] Unclear cases go to a person
- [ ] The exported model gives the same answers
- [ ] The model card is filled in
- [ ] Somebody watches the model in real use

## Source

Data: [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/ml/datasets/Optical+Recognition+of+Handwritten+Digits), E. Alpaydin and C. Kaynak, in the version of scikit-learn. All results were measured with the code of this guide on 27 December 2026.
