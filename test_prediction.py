from predict import predict_fraud

sample_claim = {
    "Month": "Dec",
    "WeekOfMonth": 2,
    "DayOfWeek": "Monday",
    "Make": "Honda",
    "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Tuesday",
    "MonthClaimed": "Dec",
    "WeekOfMonthClaimed": 2,
    "Sex": "Female",
    "MaritalStatus": "Single",
    "PolicyType": "Sedan - Collision",
    "VehicleCategory": "Sport",
    "VehiclePrice": "20000 to 29000",
    "Deductible": 400,
    "DriverRating": 1,
    "Days_Policy_Accident": "more than 30",
    "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "none",
    "AgeOfVehicle": "7 years",
    "AgeOfPolicyHolder": "26 to 30",
    "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle",
    "Year": 1995
}

result = predict_fraud(sample_claim)

print(result)