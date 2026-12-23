# Question failures

Live API run with claude-haiku-5-5 on 2026-12-23, replayed from saved responses

## Which store had the largest percentage growth last week versus the prior week?

Outside the supported measures

Expected [['TX_1', -0.9178611881420147]]. Returned None.

## How many days in the past four weeks did Texas outsell Wisconsin?

Outside the supported measures

Expected [[1.0]]. Returned None.

# Misses on the new questions

## How many food units do we expect to sell each day in Texas over the next seven days?

Expected plan {'period': 'next', 'measure': 'sum', 'store': 'TX_1', 'category': 'FOODS', 'group': 'day', 'rank': 'none'}. Model plan {'period': 'next', 'measure': 'daily_mean', 'store': 'TX_1', 'category': 'FOODS', 'group': 'none', 'rank': 'none'}.

## How many hobby units did California sell during March 2015?

Expected plan {'measure': 'unsupported'}. Model plan {'period': 'all', 'measure': 'sum', 'store': 'CA_1', 'category': 'HOBBIES', 'group': 'none', 'rank': 'none'}.

## Why did household sales in Texas change between the last two weeks?

Expected plan {'measure': 'unsupported'}. Model plan {'period': 'week', 'measure': 'change', 'store': 'TX_1', 'category': 'HOUSEHOLD', 'group': 'none', 'rank': 'none'}.