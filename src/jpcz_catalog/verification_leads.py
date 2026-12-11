"""Verification lead configuration, separate from Notebook 36's map defaults."""
import sys

DEFAULT_VERIFICATION_DAYS = (1, 3, 5, 6, 7, 8, 9, 10)


def configure_verification_leads(days=DEFAULT_VERIFICATION_DAYS, *, namespace=None):
    """Configure this verification session without changing archive/cache identities.

    Older Python callers keep their three-lead defaults until explicitly configured.
    Standalone Colab helpers share one namespace; installed package modules do not.
    Notebook 36's default forecast_requests() is deliberately left unchanged.
    """
    values = tuple(days)
    if (not values or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 15 for v in values)
            or tuple(sorted(set(values))) != values):
        raise ValueError('Lead days must be distinct increasing integers from 1 through 15.')
    hours = tuple(v * 24 for v in values)
    if namespace is not None:
        namespace['LEAD_HOURS'] = hours
    for name in ('ensemble_verification', 'verification_workflow', 'continuous_skill',
                 'event_group_reports', 'corp_reliability'):
        module = sys.modules.get('jpcz_catalog.' + name)
        if module is not None:
            module.LEAD_HOURS = hours
    return hours
