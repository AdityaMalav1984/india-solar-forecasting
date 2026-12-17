Subject: Confirmation of timestamp timezone and interval convention — Grid-India dataset (DOI: 10.17632/y58jknpgs8.2)

Dear Professor Kalita,

I am using the Grid-India / NERLDC national demand, solar and wind generation dataset published on Mendeley Data (DOI: 10.17632/y58jknpgs8.2) for an academic forecasting study. The Excel files contain a timezone-naive `Time` / `Timestamp` column, and the public dataset description does not state the timezone.

Could you please confirm the following for the underlying NERLDC/Grid-India export?

1. Are the timestamp values recorded in Indian Standard Time (IST, UTC+05:30) or Coordinated Universal Time (UTC)?
2. Does each timestamp represent the beginning or the end of the sampling interval?
3. Is the same convention used consistently across the 5-minute files (2021–2022), 10-second files (2023), and hourly file (January 2024–June 2025)?
4. Were any timezone conversions, daylight-saving adjustments, or clock corrections applied when preparing the Mendeley files?
5. If available, could you point me to the NERLDC/Grid-India export documentation or OSI PI historian configuration that records the source timezone?

I am asking because the pipeline aligns these timestamps with NASA POWER hourly weather data. I do not want to state that the Grid-India timestamps are IST unless the source convention is documented or confirmed.

A brief written confirmation would be sufficient, and I would acknowledge the clarification in the paper's data and preprocessing section.

Thank you for your time and for making the dataset available.

Kind regards,
Aditya Malav
B.Tech, Computer Science and Engineering
VIT Bhopal University
