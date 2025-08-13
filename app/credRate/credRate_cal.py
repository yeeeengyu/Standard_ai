def cal_score(PH, DL, CHL, CAF, NCA, CUR):
    return (
        PH * 35 +
        DL * 25 +
        CHL * 15 +
        CAF * 10 +
        NCA * 5 +
        CUR * 10
    )

def grade_classify(score):
    if score >= 801:
        return "1등급"
    elif score >= 651:
        return "2등급"
    elif score >= 501:
        return "3등급"
    elif score >= 351:
        return "4등급"
    else:
        return "5등급"