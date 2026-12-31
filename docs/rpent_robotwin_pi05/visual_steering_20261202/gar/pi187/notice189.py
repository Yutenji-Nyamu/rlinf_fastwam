"""Only the execution budget. No additional sensor data or route labels."""
def message(left,remaining):
    lower=max(1,left-160*remaining)
    if lower<=1:return ''
    extra=(' 本轮无法直控，请用accept、pick或edit。' if lower>60 else ' 直控时最后一个目标也要达到这个步数。')
    return f'给后续每段留一次观察，本轮至少要执行{lower}步。until填0或不小于{lower}。'+extra
